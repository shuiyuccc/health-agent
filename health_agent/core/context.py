"""
context_manager.py — 对话上下文管理器
=====================================
基于"新近性 + 相关性"双维度评分，从历史对话中智能选取最重要的上下文。

核心策略：
  1. 将 memory_messages 按 user/assistant 配对为"对话组"（ConversationPair）
  2. 最近 N 组无条件保留（不参与评分筛选）
  3. 更早的对话组：LLM 一次调用批量给出相关性分数 + 位置计算新近性分数
  4. 按对话组粒度原子选取——同组内两条消息绑定，不会只取半组
  5. 过滤低于最小相关性阈值的信息

使用方式：
    builder = ContextBuilder(llm=llm)
    selected = builder.build(memory_messages, current_user_input)
"""

import json
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from health_agent.core.client import DeepSeekClient


# ---------------------------------------------------------------------------
#  配置参数 —— 可根据场景调整
# ---------------------------------------------------------------------------

@dataclass
class ContextConfig:
    """上下文构建配置。

    所有参数均可在实例化 ContextBuilder 时覆盖。

    Attributes:
        recent_pairs: 无条件保留的最近对话组数（默认 5 组 = 10 条消息）
        max_extra_pairs: 从旧历史中最多额外选取的对话组数（默认 5 组）
        recency_weight: 新近性权重，与 relevance_weight 相加必须为 1.0
        relevance_weight: 相关性权重
        min_relevance: 最低相关性阈值，低于此值的对话组不会入选
    """
    recent_pairs: int = 5
    max_extra_pairs: int = 5
    recency_weight: float = 0.3
    relevance_weight: float = 0.7
    min_relevance: float = 0.05


    def __post_init__(self):
        # 校验参数合法性
        assert self.recent_pairs > 0, "recent_pairs 必须 > 0"
        assert self.max_extra_pairs >= 0, "max_extra_pairs 必须 >= 0"
        assert 0.0 <= self.min_relevance <= 1.0, "min_relevance 必须在 [0, 1] 范围内"
        total = self.recency_weight + self.relevance_weight
        assert abs(total - 1.0) < 1e-6, (
            f"recency_weight + relevance_weight 必须等于 1.0，当前和为 {total}"
        )


# ---------------------------------------------------------------------------
#  数据结构
# ---------------------------------------------------------------------------

@dataclass
class ConversationPair:
    """一次完整的问答对话组。

    一个 ConversationPair 包含一条 user 消息和紧随其后的一条 assistant 消息。
    选取时以组为原子单位——要么两条全取，要么全不取。

    Attributes:
        index: 在 memory_messages 中的起始位置（user 消息的索引）
        user_msg: 用户消息 dict（{"role": "user", "content": ...}）
        assistant_msg: 助手消息 dict（{"role": "assistant", "content": ...}），
                       可能为 None（如对话尚未完成）
        recency_score: 新近性分数（0.0~1.0，越近越高）
        relevance_score: 与当前用户输入的相关性分数（0.0~1.0）
        combined_score: 加权合并分数
    """
    index: int
    user_msg: dict
    assistant_msg: dict | None = None
    recency_score: float = 0.0
    relevance_score: float = 0.0
    combined_score: float = 0.0

    @property
    def content_text(self) -> str:
        """用于相关性计算的文本（user 内容 + assistant 内容）。"""
        parts = [self.user_msg.get("content", "")]
        if self.assistant_msg and self.assistant_msg.get("content"):
            parts.append(self.assistant_msg["content"])
        return " ".join(parts)


# ---------------------------------------------------------------------------
#  LLM 相关性批量打分提示词
# ---------------------------------------------------------------------------

LLM_SCORING_PROMPT = """你是一个对话相关性评估助手。

下面会给你一组历史对话编号列表，以及用户当前的最新提问。
请你对每一段历史对话，判断它与当前提问的内容相关性。

打分规则：
- 1.0：高度相关（直接讨论同一问题、同一指标、同一主题）
- 0.7~0.9：比较相关（涉及相关领域或可作为背景参考）
- 0.3~0.6：略微相关（提到过类似概念但不是核心内容）
- 0.0：完全无关（闲聊、不相关的话题）

请严格按以下 JSON 数组格式输出（不要包含任何其他文字）：
[{"i": 编号, "r": 相关性分数}, ...]

只输出相关性分数 > 0 的条目。如果没有相关的，输出空数组 []。

示例输入：
用户当前提问：我的血压最近怎么样？
历史对话：
0 | 用户:今天天气不错  | 助手:是的，适合出去走走
1 | 用户:我今天血压140/90  | 助手:已记录，偏高需要注意
2 | 用户:中午吃了炸鸡  | 助手:高油高热量，建议减少频率

示例输出：
[{"i":1,"r":1.0}]
"""


# ---------------------------------------------------------------------------
#  通用压缩提示词（落选对话摘要 + _loop 操作历史压缩 共用）
# ---------------------------------------------------------------------------

COMPRESS_PROMPT = """你是一个信息压缩助手。下面是一组对话/操作记录，请用简洁的要点提炼其中的关键信息和操作。

规则：
- 只提取客观事实（数字、指标、事件、操作名称、关键结果）
- 去除冗余描述、无关闲聊、重复内容
- 使用有序列表，每条 1 行，不超过 1 句话

输出格式：直接输出压缩文本，不要加任何前缀或标记。"""


# ---------------------------------------------------------------------------
#  共享压缩函数（落选摘要 + _loop 压缩 共用 LLM 调用）
# ---------------------------------------------------------------------------

def _compress_text(text: str, llm: "DeepSeekClient") -> str | None:
    """调用 LLM 将文本压缩为简洁摘要。

    Args:
        text: 待压缩的原始文本
        llm: LLM 客户端

    Returns:
        str | None: 压缩后的文本，失败返回 None
    """
    try:
        response = llm.chat(
            [
                {"role": "system", "content": COMPRESS_PROMPT},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
        )
        return response.strip() if response else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
#  ContextBuilder
# ---------------------------------------------------------------------------

class ContextBuilder:
    """对话上下文构建器。

    在每次用户发起新对话时调用，从历史记忆（memory_messages）中智能选取
    最有价值的上下文，返回精简后的消息列表。

    区别于 _loop 内的上下文压缩（_loop 里保留 tool_calls 链路），
    本类专注于"跨轮次"的对话历史选取。
    """

    def __init__(
        self,
        scoring_llm: "DeepSeekClient | None" = None,
        abstract_llm: "DeepSeekClient | None" = None,
        config: ContextConfig | None = None,
    ):
        """初始化上下文构建器。

        Args:
            scoring_llm: 用于相关性打分的 LLM 客户端（None 则走 TF-IDF 纯算法）
            abstract_llm: 用于落选摘要的 LLM 客户端（None 则拼接首句）
            config: 上下文构建配置，不传则使用默认值
        """
        self.scoring_llm = scoring_llm
        self.abstract_llm = abstract_llm
        self.config = config or ContextConfig()

    # ------------------------------------------------------------------
    #  公开方法
    # ------------------------------------------------------------------

    def build(
        self, memory_messages: list[dict], current_user_input: str
    ) -> tuple[list[dict], str | None]:
        """从历史记忆中选取上下文消息，并对落选旧对话生成摘要。

        流程：
          1. 将历史消息拆分为对话组
          2. 最近 recent_pairs 组无条件保留
          3. 对旧消息按 (recency + relevance) 打分排序
          4. 选取最多 max_extra_pairs 组
          5. 落选的旧对话组形成摘要（拼入 system prompt）
          6. 展开为消息列表返回

        Args:
            memory_messages: 所有历史消息（role 为 user/assistant 的列表）
            current_user_input: 当前用户输入，用于相关性计算

        Returns:
            tuple[list[dict], str | None]:
              - messages: 选取后的消息列表（仅 user 和 assistant 角色）
              - abstract: 落选旧对话的摘要文本，无落选时返回 None
        """
        if not memory_messages:
            return [], None

        pairs = self._build_pairs(memory_messages)
        if not pairs:
            return [], None

        total = len(pairs)

        # 最近 N 组无条件保留
        recent_count = min(self.config.recent_pairs, total)
        recent_pairs = pairs[-recent_count:]
        old_pairs = pairs[:-recent_count] if total > recent_count else []

        selected = list(recent_pairs)
        rejected_pairs: list[ConversationPair] = []

        # 对旧消息打分并竞争选取
        if old_pairs and self.config.max_extra_pairs > 0:
            self._score_pairs(old_pairs, current_user_input)
            scored_pairs = self._select_by_score(old_pairs, self.config.max_extra_pairs)
            selected = scored_pairs + list(recent_pairs)
            # 找出落选的旧对话组
            scored_indices = {p.index for p in scored_pairs}
            rejected_pairs = [p for p in old_pairs if p.index not in scored_indices]

        # 落选旧对话生成摘要
        abstract = self._build_abstract(rejected_pairs)

        # 按原始 index 排序，保持时间顺序
        selected.sort(key=lambda p: p.index)

        # 展开为消息列表
        messages: list[dict] = []
        for pair in selected:
            messages.append(pair.user_msg)
            if pair.assistant_msg:
                messages.append(pair.assistant_msg)

        return messages, abstract

    def _build_abstract(self, rejected_pairs: list["ConversationPair"]) -> str | None:
        """为落选的旧对话组生成摘要。

        - 有 abstract_llm：调用 LLM 压缩
        - 无 abstract_llm：直接拼接各对话的 user 首句（降级）
        - 无落选对话：返回 None
        """
        if not rejected_pairs:
            return None

        sample = rejected_pairs[:20]

        # 格式化为文本
        lines: list[str] = []
        for pair in sample:
            user = (pair.user_msg.get("content") or "")[:100]
            assistant = ""
            if pair.assistant_msg is not None:
                assistant = (pair.assistant_msg.get("content") or "")[:100]
            lines.append(f"用户:{user} | 助手:{assistant}")
        text = "\n".join(lines)

        if self.abstract_llm is not None:
            result = _compress_text(text, self.abstract_llm)
            if result:
                return result

        # 降级：拼接首句
        snippets: list[str] = []
        for pair in sample:
            content = pair.user_msg.get("content", "")
            if content:
                snippets.append(content[:40])
        return " | ".join(snippets) if snippets else None

    # ------------------------------------------------------------------
    #  类方法：_loop 内上下文压缩
    # ------------------------------------------------------------------

    @classmethod
    def compress_loop_messages(
        cls,
        messages: list[dict],
        pre_loop_count: int,
        llm: "DeepSeekClient",
        keep_rounds: int = 3,
    ) -> list[dict]:
        """压缩 _loop 内的上下文消息（调用 LLM 生成摘要）。

        策略：
          - Layer 0（前 pre_loop_count 条）：完整保留
          - 最近 keep_rounds 轮：完整保留
          - 中间轮次：LLM 压缩为一条 [操作历史] user 消息

        Args:
            messages: 当前完整消息列表
            pre_loop_count: Layer 0 的消息条数
            llm: LLM 客户端（必须，用于压缩）
            keep_rounds: 保留的最近轮数（默认 3）

        Returns:
            list[dict]: 压缩后的消息列表
        """
        if len(messages) <= pre_loop_count:
            return messages

        layer0 = messages[:pre_loop_count]
        loop_msgs = messages[pre_loop_count:]

        # 按轮次分组：一轮 = assistant(含 tool_calls) + 后续 tool 消息
        rounds: list[list[dict]] = []
        current_round: list[dict] = []
        for m in loop_msgs:
            role = m.get("role", "")
            if role == "assistant" and m.get("tool_calls"):
                if current_round:
                    rounds.append(current_round)
                current_round = [m]
            else:
                current_round.append(m)
        if current_round:
            rounds.append(current_round)

        total_rounds = len(rounds)
        if total_rounds <= keep_rounds:
            return messages

        # 最后 keep_rounds 轮保留，中间轮次压缩
        keep_from = total_rounds - keep_rounds
        middle_rounds = rounds[:keep_from]
        recent_rounds = rounds[keep_from:]

        # 格式化中间轮次为文本，交给 LLM 压缩
        lines: list[str] = []
        for r_idx, rnd in enumerate(middle_rounds, 1):
            tool_names: list[str] = []
            results_text: list[str] = []
            for m in rnd:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        name = tc.get("function", {}).get("name", "?")
                        tool_names.append(name)
                if m.get("role") == "tool":
                    content = m.get("content", "")
                    if content:
                        results_text.append(content[:200])
            tools_str = "+".join(tool_names) if tool_names else "?"
            result_str = " → ".join(results_text) if results_text else ""
            lines.append(f"第{r_idx}轮 调用:{tools_str} 结果:{result_str}")

        text_to_compress = "\n".join(lines)
        compressed = _compress_text(text_to_compress, llm)

        # LLM 压缩失败时的兜底：简单拼接
        if not compressed:
            snippets: list[str] = []
            for r_idx, rnd in enumerate(middle_rounds, 1):
                names: list[str] = []
                for m in rnd:
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        for tc in m["tool_calls"]:
                            names.append(tc.get("function", {}).get("name", "?"))
                snippets.append(f"{r_idx}. {'+'.join(names)}")
            compressed = " | ".join(snippets)

        summary_msg = {"role": "user", "content": f"[操作历史]\n{compressed}"}

        # 重建消息
        result = list(layer0)
        result.append(summary_msg)
        for rnd in recent_rounds:
            result.extend(rnd)
        return result

    # ------------------------------------------------------------------
    #  内部方法
    # ------------------------------------------------------------------

    def _build_pairs(self, messages: list[dict]) -> list[ConversationPair]:
        """将消息列表拆分为 user+assistant 对话组。

        规则：每遇到一个 role=user 的消息就开始一组新对话，
              紧随其后的第一个 role=assistant 消息作为其回答。
              如果 user 之后没有 assistant（会话未完成），assistant 留 None。
        """
        pairs: list[ConversationPair] = []
        pending_user: dict | None = None
        pending_index: int = 0

        for i, msg in enumerate(messages):
            role = msg.get("role", "")
            if role == "user":
                # 如果之前有未配对的 user，先落盘
                if pending_user is not None:
                    pairs.append(ConversationPair(
                        index=pending_index,
                        user_msg=pending_user,
                        assistant_msg=None,
                    ))
                pending_user = msg
                pending_index = i
            elif role == "assistant":
                if pending_user is not None:
                    pairs.append(ConversationPair(
                        index=pending_index,
                        user_msg=pending_user,
                        assistant_msg=msg,
                    ))
                    pending_user = None
                # 孤立的 assistant 忽略

        # 末尾未配对的 user
        if pending_user is not None:
            pairs.append(ConversationPair(
                index=pending_index,
                user_msg=pending_user,
                assistant_msg=None,
            ))

        return pairs

    def _score_pairs(self, pairs: list[ConversationPair], current_user_input: str) -> None:
        """给一组对话组计算新近性分数和相关性分数。

        分数直接写入 pair 的 recency_score / relevance_score / combined_score 字段。

        新近性：基于 pair 在原始列表中的位置，最新 = 1.0，最旧 = 0.0
        相关性：有 LLM 时一次调用批量打分，无 LLM 时降级为关键词命中率
        """
        if not pairs:
            return

        n = len(pairs)

        # 相关性：优先 LLM 批量打分（一次调用），不可用时降级为 TF-IDF
        relevance_map: dict[int, float] = {}
        if self.scoring_llm is not None:
            relevance_map = self._llm_score_relevance(pairs, current_user_input)
        if not relevance_map:
            relevance_map = self._tfidf_score_pairs(pairs, current_user_input)

        for pos, pair in enumerate(pairs):
            # 新近性：位置越靠后（越新）分数越高
            pair.recency_score = (pos + 1) / n if n > 0 else 0.0

            # 相关性：从 LLM 或关键词结果中取
            pair.relevance_score = relevance_map.get(pos, 0.0)

            # 合并分数
            pair.combined_score = (
                pair.recency_score * self.config.recency_weight
                + pair.relevance_score * self.config.relevance_weight
            )

    def _llm_score_relevance(
        self, pairs: list[ConversationPair], current_user_input: str
    ) -> dict[int, float]:
        """调用 LLM 一次，给所有对话组批量打出相关性分数。

        Args:
            pairs: 旧对话组列表
            current_user_input: 用户当前提问

        Returns:
            dict[int, float]: {pair在pairs中的位置索引: 相关性分数}
        """
        # 构建历史对话文本（每条截断 200 字防止过长）
        lines: list[str] = []
        for i, pair in enumerate(pairs):
            user_text = (pair.user_msg.get("content") or "")[:200]
            assistant_text = ""
            if pair.assistant_msg is not None:
                assistant_text = (pair.assistant_msg.get("content") or "")[:200]
            lines.append(
                f"{i} | 用户:{user_text} | 助手:{assistant_text}"
            )

        history_block = "\n".join(lines)
        user_message = (
            f"用户当前提问：{current_user_input}\n"
            f"历史对话：\n{history_block}"
        )

        try:
            response = self.scoring_llm.chat(
                [
                    {"role": "system", "content": LLM_SCORING_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.0,
            )
        except Exception:
            return {}

        # 解析 LLM 返回的 JSON
        return self._parse_relevance_json(response, len(pairs))

    @staticmethod
    def _parse_relevance_json(raw: str, pair_count: int) -> dict[int, float]:
        """从 LLM 返回的原始文本中提取相关性分数。

        容错设计：
          - 忽略 markdown 代码块标记（```json ... ```）
          - 兼容单条对象 {"i":0,"r":0.8} 和数组 [{"i":0,"r":0.8}, ...]
          - 校验 i 范围，r 值夹到 [0, 1]
        """
        # 去掉可能包裹的 markdown 代码块
        cleaned = raw.strip()
        m = re.search(r'\[.*\]', cleaned, re.DOTALL)
        if not m:
            m = re.search(r'\{[^}]*"i"\s*:\s*\d+[^}]*\}', cleaned)
            if m:
                cleaned = f"[{m.group()}]"
            else:
                return {}
        else:
            cleaned = m.group()

        try:
            items = json.loads(cleaned)
        except json.JSONDecodeError:
            return {}

        if isinstance(items, dict):
            items = [items]

        result: dict[int, float] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            i = item.get("i")
            r = item.get("r")
            if not isinstance(i, int) or not isinstance(r, (int, float)):
                continue
            if 0 <= i < pair_count:
                result[i] = max(0.0, min(1.0, float(r)))
        return result

    def _tfidf_score_pairs(
        self, pairs: list[ConversationPair], current_user_input: str
    ) -> dict[int, float]:
        """纯算法打分：TF-IDF + 余弦相似度。

        一条 LLM 都不调，纯 Python 计算，O(N) 极快。

        步骤：
          1. 对 query 和每个 pair 做 bigram 分词
          2. 把 query + 所有 pairs 当作"文档集合"，计算每个 bigram 的 IDF
          3. 每个文档用 TF-IDF 向量表示
          4. 计算 query 向量与每个 pair 向量的余弦相似度作为相关性分数

        相比简单命中率，TF-IDF 会自动：
          - 压低高频噪声词（如"今天""怎么"到处出现 → IDF→0）
          - 抬高罕见关键信号词（如"血压""抽烟"只在少数对话出现 → IDF 高）
        """
        if not pairs:
            return {}

        # 1. bigram 分词：query + 每个 pair
        query_tokens = self._tokenize(current_user_input)
        all_doc_tokens: list[set[str]] = []
        all_doc_tokens.append(query_tokens)  # index 0 = query
        for pair in pairs:
            all_doc_tokens.append(self._tokenize(pair.content_text))

        # 2. 计算 IDF：log(总文档数 / 包含词的文档数)
        total_docs = len(all_doc_tokens)
        doc_freq: dict[str, int] = {}
        for tokens in all_doc_tokens:
            for t in tokens:
                doc_freq[t] = doc_freq.get(t, 0) + 1
        idf: dict[str, float] = {}
        for t, df in doc_freq.items():
            idf[t] = math.log(total_docs / df)

        # 3. 构建 TF-IDF 向量（L2 归一化）
        def _tfidf_vector(tokens: set[str]) -> dict[str, float]:
            vec: dict[str, float] = {}
            for t in tokens:
                # TF 用 1（词在文档中出现则贡献 IDF），对于短文本够用
                vec[t] = idf.get(t, 0.0)
            # L2 归一化
            norm = math.sqrt(sum(v * v for v in vec.values()))
            if norm > 0:
                for t in vec:
                    vec[t] /= norm
            return vec

        query_vec = _tfidf_vector(query_tokens)
        if not query_vec:
            return {}

        # 4. 余弦相似度 = query_vec · doc_vec（因为各自已 L2 归一化）
        results: dict[int, float] = {}
        for i, pair in enumerate(pairs):
            pair_vec = _tfidf_vector(all_doc_tokens[i + 1])  # +1 跳过 query
            if not pair_vec:
                results[i] = 0.0
                continue
            # 点积 = cos similarity（已归一化）
            sim = sum(query_vec.get(t, 0.0) * pair_vec.get(t, 0.0) for t in query_vec)
            results[i] = sim
        return results

    def _select_by_score(
        self, pairs: list[ConversationPair], max_pairs: int
    ) -> list[ConversationPair]:
        """按 combined_score 从高到低选取最多 max_pairs 组。

        过滤规则：
          - combined_score 低于 min_relevance 的直接丢弃
          - 同组 user+assistant 保持原子性（天然保证，无需额外处理）

        Args:
            pairs: 已打分的对话组列表
            max_pairs: 最多选取组数

        Returns:
            list[ConversationPair]: 按 index 升序排列的选中组
        """
        # 过滤低分
        qualified = [p for p in pairs if p.combined_score >= self.config.min_relevance]

        # 按合并分数降序排列
        qualified.sort(key=lambda p: p.combined_score, reverse=True)

        return qualified[:max_pairs]

    # ------------------------------------------------------------------
    #  工具方法
    # ------------------------------------------------------------------

    # 中文停用字：高频但无信息量的单字，tokenize 时过滤
    _CN_STOP_CHARS = set(
        "的了一是在我有着和它不人这中大上个他到也为们地来"
        "要以于时对自能会可下得说那就而及之没看但从都还去"
        "把与被用所让很又更什想多很最其如好过当只"
        "怎什么样吗吧呢啊嘛呀呗啦吗哦嗯哈"
    )

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """通用分词：中文 bigram + 英文整词，过滤停用字和短噪声。

        - 中文：提取所有连续汉字段，用相邻两字组合（bigram）作为 token
          例："血压情况"→{"血压","压情","情况"}，"血压"命中"血压"
          仅含停用字的 bigram 会被丢弃。
        - 英文/数字：按空格分割为整词，过滤掉单字符词。
        - 对大小写不敏感。
        """
        tokens: set[str] = set()
        stop = ContextBuilder._CN_STOP_CHARS

        # 预处理：去掉全角空格
        text = text.replace('\u3000', ' ')

        # 逐字符遍历，收集连续的中文 / 非中文段
        cn_buf: list[str] = []
        en_buf: list[str] = []

        for ch in text:
            cp = ord(ch)
            # CJK 统一汉字区间
            if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
                # 先刷新英文缓冲区
                if en_buf:
                    word = ''.join(en_buf).strip()
                    en_buf.clear()
                    cleaned = ''.join(c for c in word if c.isalnum())
                    if len(cleaned) >= 2:
                        tokens.add(cleaned.lower())
                    elif len(cleaned) == 1 and cleaned.isalpha():
                        # 单字母不保留（如 "a"），保留单数字
                        if cleaned.isdigit():
                            tokens.add(cleaned)
                cn_buf.append(ch)
            else:
                # 先刷新中文缓冲区
                if cn_buf:
                    ContextBuilder._emit_bigrams(cn_buf, tokens, stop)
                    cn_buf.clear()
                if ch.isalnum() or ch in (' ', '\t', '\n'):
                    en_buf.append(ch)
                elif ch.isspace() or ch in ',.;:!?，。；：！？、""''（）()【】[]《》<>':
                    if en_buf:
                        word = ''.join(en_buf).strip()
                        en_buf.clear()
                        cleaned = ''.join(c for c in word if c.isalnum())
                        if len(cleaned) >= 2:
                            tokens.add(cleaned.lower())
                        elif len(cleaned) == 1 and cleaned.isdigit():
                            tokens.add(cleaned)

        # 尾缓冲
        if cn_buf:
            ContextBuilder._emit_bigrams(cn_buf, tokens, stop)
        if en_buf:
            word = ''.join(en_buf).strip()
            cleaned = ''.join(c for c in word if c.isalnum())
            if len(cleaned) >= 2:
                tokens.add(cleaned.lower())
            elif len(cleaned) == 1 and cleaned.isdigit():
                tokens.add(cleaned)

        return tokens

    @staticmethod
    def _emit_bigrams(cn_chars: list[str], tokens: set[str], stop: set[str]) -> None:
        """从一段连续汉字中生成 unigram + bigram token。

        - unigram：每个非停用单字独立成 token（解决 bigram 位置锁死问题）
        - bigram：相邻两字组合，两个字符全是停用字的丢弃
        """
        for ch in cn_chars:
            if ch not in stop:
                tokens.add(ch)
        if len(cn_chars) >= 2:
            for i in range(len(cn_chars) - 1):
                bigram = cn_chars[i] + cn_chars[i + 1]
                if bigram[0] in stop and bigram[1] in stop:
                    continue
                tokens.add(bigram)


# ---------------------------------------------------------------------------
#  Token 估算工具（本地 tikoken，不调 API）
# ---------------------------------------------------------------------------

def count_tokens(text_or_msg: str | dict | list, encoding: str = "cl100k_base") -> int:
    """估算文本/消息/消息列表的 token 数量。

    使用 tiktoken 本地计算，不调 API，零延迟。
    DeepSeek 兼容 OpenAI tokenizer（cl100k_base），估算误差 < 5%。

    Args:
        text_or_msg:
          - str: 纯文本，直接编码
          - dict: 一条消息 {"role":"...", "content":"..."} 或 {"role":"tool","tool_call_id":"...","content":"..."}
          - list: 多条消息
        encoding: tiktoken 编码名，默认 cl100k_base

    Returns:
        int: token 数量

    Examples:
        count_tokens("你好世界")                          → 4
        count_tokens({"role":"user","content":"你好"})     → 7
        count_tokens([{"role":"system","content":"..."}])  → 全部消息的 token 总和
    """
    import tiktoken

    try:
        enc = tiktoken.get_encoding(encoding)
    except Exception:
        # 保守估算：中文 ~1.5 char/token，英文 ~4 char/token
        return _fallback_count(text_or_msg)

    if isinstance(text_or_msg, str):
        return len(enc.encode(text_or_msg))

    if isinstance(text_or_msg, list):
        total = 0
        for msg in text_or_msg:
            total += count_tokens(msg, encoding)
        # 每条消息约 3-4 token 的格式开销
        total += len(text_or_msg) * 4
        return total

    if isinstance(text_or_msg, dict):
        role = text_or_msg.get("role", "user")
        content = text_or_msg.get("content", "") or ""
        tool_call_id = text_or_msg.get("tool_call_id", "") or ""

        # role 本身约占 1 token，但在 API 消息格式中不单独计算
        total = len(enc.encode(content))
        if tool_call_id:
            total += len(enc.encode(tool_call_id)) + 4
        return total + 4  # 消息格式开销

    return 0


def _fallback_count(text_or_msg: str | dict | list) -> int:
    """tiktoken 不可用时的保守估算（字符数 / 2）。"""
    if isinstance(text_or_msg, str):
        return max(1, len(text_or_msg) // 2)
    if isinstance(text_or_msg, dict):
        content = text_or_msg.get("content", "") or ""
        return max(1, len(content) // 2) + 4
    if isinstance(text_or_msg, list):
        return sum(_fallback_count(m) for m in text_or_msg)
    return 0
