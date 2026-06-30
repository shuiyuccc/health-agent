const state = {
  user: null,
  authMode: "login",
  sessions: [],
  activeSessionId: null,
  activeRunId: null,
  sending: false,
  stopRequested: false,
  pendingMessage: null,
  runGroups: new Map(),
  sessionStreams: new Map(),  // sessionId → { controller, reader, running }
};

const els = Object.fromEntries([
  "authView", "appShell", "authForm", "authTitle", "authSubtitle", "authSubmit", "authModeToggle",
  "authError", "usernameInput", "passwordInput", "sessionList", "newSessionBtn", "messages", "composer",
  "messageInput", "sendBtn", "runStatus", "sessionTitle", "accountBtn", "accountName", "accountAvatar",
  "accountPopover", "switchAccountBtn", "logoutBtn",
].map((id) => [id, document.getElementById(id)]));

const markdown = window.marked || {
  parse(value) {
    const div = document.createElement("div");
    div.textContent = value || "";
    return div.innerHTML.replace(/\n/g, "<br>");
  },
};
if (window.marked) marked.setOptions({ breaks: true, gfm: true });

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let message = "请求失败";
    try {
      const data = await response.json();
      message = data.detail || message;
    } catch {
      message = await response.text() || message;
    }
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return response;
}

function showAuth(mode = "login") {
  state.authMode = mode;
  state.user = null;
  state.sessions = [];
  state.activeSessionId = null;
  els.appShell.hidden = true;
  els.authView.hidden = false;
  els.authForm.reset();
  els.authError.textContent = "";
  const registering = mode === "register";
  els.authTitle.textContent = registering ? "创建你的账号" : "欢迎回来";
  els.authSubtitle.textContent = registering ? "设置用户名和密码后直接开始对话" : "登录后继续你的健康对话";
  els.authSubmit.textContent = registering ? "注册并进入" : "登录";
  els.authModeToggle.textContent = registering ? "已有账号？返回登录" : "还没有账号？立即注册";
  els.passwordInput.autocomplete = registering ? "new-password" : "current-password";
  setTimeout(() => els.usernameInput.focus(), 0);
}

async function showApp(user) {
  state.user = user;
  els.authView.hidden = true;
  els.appShell.hidden = false;
  els.accountName.textContent = user.username;
  els.accountAvatar.textContent = user.username.slice(0, 1).toUpperCase();
  await loadSessions();
}

async function submitAuth(event) {
  event.preventDefault();
  const username = els.usernameInput.value.trim();
  const password = els.passwordInput.value;
  els.authError.textContent = "";
  els.authSubmit.disabled = true;
  els.authSubmit.textContent = state.authMode === "register" ? "注册中…" : "登录中…";
  try {
    const response = await api(`/api/auth/${state.authMode}`, {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
    await showApp(await response.json());
  } catch (error) {
    els.authError.textContent = error.message;
  } finally {
    els.authSubmit.disabled = false;
    els.authSubmit.textContent = state.authMode === "register" ? "注册并进入" : "登录";
  }
}

async function logout() {
  try {
    await api("/api/auth/logout", { method: "POST", body: "{}" });
  } finally {
    els.accountPopover.hidden = true;
    showAuth("login");
  }
}

function setStatus(text, running = false) {
  els.runStatus.textContent = text;
  els.runStatus.classList.toggle("running", running);
  els.sendBtn.classList.toggle("stop", running);
  els.sendBtn.textContent = running ? "停止" : "发送";
  els.sendBtn.disabled = false;
  state.sending = running;
  if (!running) state.stopRequested = false;
}

async function loadSessions(selectFirst = true) {
  const response = await api("/api/sessions");
  state.sessions = await response.json();
  renderSessions();
  if (selectFirst && !state.activeSessionId) {
    if (state.sessions.length) await loadSession(state.sessions[0].session_id);
    else await createSession();
  }
}

function renderSessions() {
  els.sessionList.innerHTML = "";
  for (const session of state.sessions) {
    const row = document.createElement("div");
    row.className = "session-row";
    const button = document.createElement("button");
    button.className = `session-item ${session.session_id === state.activeSessionId ? "active" : ""}`;
    const channel = session.channel === "feishu" ? '<span class="channel-badge">飞书</span>' : "";
    button.innerHTML = `<div class="session-title"></div><div class="session-meta">${session.message_count || 0} 条消息 ${channel}</div>`;
    button.querySelector(".session-title").textContent = session.title || "新的对话";
    button.addEventListener("click", () => loadSession(session.session_id));
    const deleteBtn = document.createElement("button");
    deleteBtn.className = "session-delete-btn";
    deleteBtn.title = "删除此会话";
    deleteBtn.textContent = "×";
    deleteBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      deleteSession(session.session_id);
    });
    row.append(button, deleteBtn);
    els.sessionList.appendChild(row);
  }
}

async function deleteSession(sessionId) {
  if (!confirm("确定要删除这条会话记录吗？删除后无法恢复。")) return;
  try {
    // 如果要删除的是正在运行的会话，先停止
    if (state.activeSessionId === sessionId && state.sending) {
      try {
        await api(`/api/sessions/${sessionId}/stop`, { method: "POST", body: "{}" });
      } catch (_) {}
      const stream = state.sessionStreams.get(sessionId);
      if (stream) {
        if (stream.reader) await stream.reader.cancel();
        if (stream.controller) stream.controller.abort();
        cleanupSessionStream(sessionId);
      }
      state.sending = false;
      state.stopRequested = false;
    }
    await api(`/api/sessions/${sessionId}`, { method: "DELETE" });
    state.sessions = state.sessions.filter((item) => item.session_id !== sessionId);
    if (state.activeSessionId === sessionId) {
      state.activeSessionId = null;
      if (state.sessions.length) await loadSession(state.sessions[0].session_id);
      else await createSession();
    } else renderSessions();
  } catch (error) {
    alert(`删除失败：${error.message}`);
  }
}

async function createSession() {
  const response = await api("/api/sessions", { method: "POST", body: "{}" });
  const session = await response.json();
  await loadSessions(false);
  await loadSession(session.session_id);
}

async function loadSession(sessionId) {
  // 切换到同一个会话，无需操作
  if (sessionId === state.activeSessionId) return;

  state.activeSessionId = sessionId;
  state.runGroups.clear();
  renderSessions();

  // 恢复该会话的运行状态
  const stream = state.sessionStreams.get(sessionId);
  if (stream && stream.running) {
    state.sending = true;
    els.sendBtn.classList.add("stop");
    els.sendBtn.textContent = "停止";
    els.sendBtn.disabled = false;
    els.runStatus.textContent = "执行中";
    els.runStatus.classList.add("running");
  } else {
    state.sending = false;
    state.stopRequested = false;
    els.sendBtn.classList.remove("stop");
    els.sendBtn.textContent = "发送";
    els.sendBtn.disabled = false;
    els.runStatus.textContent = "就绪";
    els.runStatus.classList.remove("running");
  }

  const session = state.sessions.find((item) => item.session_id === sessionId);
  els.sessionTitle.textContent = session?.title || "新的对话";
  const response = await api(`/api/sessions/${sessionId}`);
  const data = await response.json();
  renderConversation(data.messages, data.events);
}

function clearEmpty() {
  els.messages.querySelector(".empty")?.remove();
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function createGroup(runId) {
  clearEmpty();
  const group = document.createElement("article");
  group.className = "message-group";
  group.dataset.runId = runId || "";
  const timeline = document.createElement("div");
  timeline.className = "timeline";
  group.appendChild(timeline);
  els.messages.appendChild(group);
  const entry = { group, timeline, userBubble: null, assistantBubble: null };
  if (runId) state.runGroups.set(runId, entry);
  return entry;
}

function getGroup(runId) {
  return state.runGroups.get(runId) || createGroup(runId);
}

function addBubble(groupEntry, role, content, filePaths) {
  clearEmpty();
  const bubble = document.createElement("div");
  bubble.className = `bubble ${role}`;
  if (role === "assistant") {
    bubble.classList.add("markdown");
    bubble.innerHTML = markdown.parse(content || "");
    groupEntry.group.appendChild(bubble);
    groupEntry.assistantBubble = bubble;
  } else {
    let displayContent = content || "";
    if (filePaths && filePaths.length > 0) {
      displayContent = stripFileNotice(displayContent);
    }
    if (displayContent) {
      const textDiv = document.createElement("div");
      textDiv.textContent = displayContent;
      bubble.appendChild(textDiv);
    }
    if (filePaths && filePaths.length > 0) {
      const filesDiv = document.createElement("div");
      filesDiv.className = "msg-attachments";
      filesDiv.innerHTML = filePaths.map(renderAttachmentHTML).join("");
      bubble.appendChild(filesDiv);
    }
    groupEntry.group.insertBefore(bubble, groupEntry.timeline);
    groupEntry.userBubble = bubble;
  }
  scrollToBottom();
}

function stripFileNotice(content) {
  const idx = content.indexOf("用户上传了以下文件：");
  if (idx !== -1) return content.substring(0, idx).trim();
  return content;
}

function renderAttachmentHTML(filePath) {
  const ext = filePath.split(".").pop().toLowerCase();
  const url = `/files/${filePath}`;
  if (["jpg", "jpeg", "png", "bmp", "webp", "gif"].includes(ext)) {
    return `<a href="${url}" target="_blank"><img src="${url}" class="msg-attachment-img" alt="附件图片" loading="lazy"/></a>`;
  }
  if (ext === "pdf") {
    return `<a href="${url}" target="_blank" class="msg-attachment-file">📄 ${escHtml(filePath.split("/").pop())}</a>`;
  }
  return `<a href="${url}" target="_blank" class="msg-attachment-file">📎 ${escHtml(filePath.split("/").pop())}</a>`;
}

function eventLabel(type, tag) {
  return ({
    router: "路由判断", plan: "执行计划", step_start: "步骤开始", step_result: "步骤结果",
    thought: "思考过程", tool_call: "工具调用", tool_result: "工具结果", finish: "最终结果",
    model_input: "模型输入", model_output: "模型输出", model_content_redirect: "模型重定向",
    session_start: "会话开始", error: "错误",
  })[type] || tag || type;
}

function payloadText(payload) {
  if (payload === undefined || payload === null || payload === "") return "";
  return typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
}

function addEvent(runId, event) {
  const group = getGroup(runId);
  const details = document.createElement("details");
  details.className = `event ${event.type || ""}`;
  details.open = new Set(["router", "plan", "step_start", "step_result", "finish", "error"]).has(event.type);
  const summary = document.createElement("summary");
  const title = document.createElement("span");
  title.className = "event-title";
  title.textContent = eventLabel(event.type, event.tag);
  const text = document.createElement("span");
  text.className = "event-summary";
  text.textContent = event.summary || "";
  summary.append(title, text);
  details.appendChild(summary);
  const payload = payloadText(event.payload);
  if (payload) {
    const body = document.createElement("div");
    body.className = "event-body";
    const pre = document.createElement("pre");
    pre.textContent = payload;
    body.appendChild(pre);
    details.appendChild(body);
  }
  group.timeline.appendChild(details);
  scrollToBottom();
}

function addFollowUpRequest(event) {
  const group = getGroup(event.run_id || state.activeRunId);
  const details = document.createElement("details");
  details.className = "event ask";
  details.open = true;
  const summary = document.createElement("summary");
  summary.innerHTML = '<span class="event-title">需要补充信息</span>';
  const text = document.createElement("span");
  text.className = "event-summary";
  text.textContent = event.question || event.summary || "";
  summary.appendChild(text);
  details.appendChild(summary);
  const body = document.createElement("div");
  body.className = "event-body follow-up-box";
  const question = document.createElement("div");
  question.className = "follow-up-question";
  question.textContent = event.question || event.summary || "";
  const form = document.createElement("form");
  form.className = "follow-up-form";
  const input = document.createElement("textarea");
  input.rows = 2;
  input.placeholder = "补充回答后，智能体会继续执行";
  const button = document.createElement("button");
  button.type = "submit";
  button.textContent = "提交补充";
  form.append(input, button);
  body.append(question, form);
  details.appendChild(body);
  group.timeline.appendChild(details);
  form.addEventListener("submit", async (submitEvent) => {
    submitEvent.preventDefault();
    const answer = input.value.trim();
    if (!answer) return;
    input.disabled = true;
    button.disabled = true;
    button.textContent = "已提交";
    await api(`/api/followups/${event.follow_up_id}`, { method: "POST", body: JSON.stringify({ answer }) });
  });
  input.focus();
  scrollToBottom();
}

function renderConversation(messages, events) {
  els.messages.innerHTML = "";
  state.runGroups.clear();
  if (!messages.length) {
    els.messages.innerHTML = '<div class="empty"><h3>开始一次健康记录或分析</h3><p>例如：今天早上体重 65.2kg，血压 138/88；或帮我分析最近三个月健康趋势。</p></div>';
    return;
  }
  const eventsByRun = new Map();
  for (const event of events) {
    if (!eventsByRun.has(event.run_id)) eventsByRun.set(event.run_id, []);
    eventsByRun.get(event.run_id).push(event);
  }
  for (const message of messages) {
    const runId = message.run_id || `message-${message.message_id}`;
    const group = getGroup(runId);
    if (message.role === "user") {
      addBubble(group, "user", message.content, message.file_paths);
      for (const event of eventsByRun.get(runId) || []) addEvent(runId, event);
    } else if (message.role === "assistant") addBubble(group, "assistant", message.content);
  }
  scrollToBottom();
}

async function sendMessage(content, filePaths = []) {
  if (!state.activeSessionId) return;
  if (state.sending) {
    state.pendingMessage = { content, filePaths };
    await stopCurrentRun("正在停止");
    return;
  }
  setStatus("执行中", true);
  const controller = new AbortController();
  state.sessionStreams.set(state.activeSessionId, { controller, reader: null, running: true });
  const body = JSON.stringify({ content, file_paths: filePaths });
  let response;
  try {
    response = await fetch(`/api/sessions/${state.activeSessionId}/messages`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body,
      signal: controller.signal,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      cleanupSessionStream(state.activeSessionId);
      return;
    }
    throw err;
  }
  if (response.status === 401) {
    showAuth("login");
    throw new Error("登录已失效，请重新登录");
  }
  if (!response.ok || !response.body) {
    setStatus("出错", false);
    throw new Error(await response.text());
  }
  const reader = response.body.getReader();
  // 更新 stream 记录
  const sid = state.activeSessionId;
  state.sessionStreams.set(sid, { controller, reader, running: true });
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) if (line.trim()) handleStreamEvent(JSON.parse(line));
    }
  } catch (err) {
    // reader.cancel() 后 read() 返回 {done: true}，不会抛异常
  }
  if (buffer.trim()) handleStreamEvent(JSON.parse(buffer));
  // 流自然结束，清除记录
  const stream = state.sessionStreams.get(sid);
  if (stream && stream.reader === reader) {
    cleanupSessionStream(sid);
  }
  // 只有当前活跃会话才重置 UI
  if (state.activeSessionId === sid) {
    setStatus("就绪", false);
  }
  await loadSessions(false);
  if (state.pendingMessage) {
    const next = state.pendingMessage;
    state.pendingMessage = null;
    if ((next.content || "").trim() || (next.filePaths || []).length) {
      await sendMessage(next.content, next.filePaths || []);
    }
  }
}

function cleanupSessionStream(sessionId) {
  const stream = state.sessionStreams.get(sessionId);
  if (stream) {
    try { stream.reader?.releaseLock(); } catch (_) {}
    stream.reader = null;
    stream.running = false;
    stream.controller = null;
    state.sessionStreams.set(sessionId, stream);
  }
}

async function stopCurrentRun(statusText = "正在停止") {
  if (!state.activeSessionId || !state.sending || state.stopRequested) return;
  state.stopRequested = true;
  setStatus(statusText, true);
  els.sendBtn.disabled = true;
  const sid = state.activeSessionId;
  // 1. 通知后端停止
  try {
    await api(`/api/sessions/${sid}/stop`, { method: "POST", body: "{}" });
  } catch (_) {}
  // 2. 取消该会话的 reader 和 controller
  const stream = state.sessionStreams.get(sid);
  if (stream) {
    if (stream.reader) await stream.reader.cancel();
    if (stream.controller) stream.controller.abort();
    cleanupSessionStream(sid);
  }
}

function handleStreamEvent(event) {
  // 守卫：只处理属于当前活跃会话的事件，防止串会话
  if (event.session_id && event.session_id !== state.activeSessionId) return;
  if (event.type === "message_user") {
    state.activeRunId = event.run_id;
    addBubble(createGroup(event.run_id), "user", event.content || event.summary, event.file_paths);
    return;
  }
  if (event.type === "assistant_message") {
    addBubble(getGroup(event.run_id), "assistant", event.content);
    return;
  }
  if (event.type === "follow_up_request") {
    addFollowUpRequest(event);
    return;
  }
  addEvent(event.run_id || state.activeRunId, event);
  if (event.type === "error") setStatus("出错", false);
}

els.authForm.addEventListener("submit", submitAuth);
els.authModeToggle.addEventListener("click", () => showAuth(state.authMode === "login" ? "register" : "login"));
els.newSessionBtn.addEventListener("click", createSession);
els.accountBtn.addEventListener("click", () => {
  els.accountPopover.hidden = !els.accountPopover.hidden;
  els.accountBtn.setAttribute("aria-expanded", String(!els.accountPopover.hidden));
});
els.switchAccountBtn.addEventListener("click", logout);
els.logoutBtn.addEventListener("click", logout);
els.composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  // 如果正在执行中，停止按钮由直接 click handler 处理，form submit 不再转发
  if (state.sending) return;
  const content = els.messageInput.value.trim();

  // 先上传附件
  const pendingFiles = state.pendingFiles || [];
  state.pendingFiles = [];

  if (pendingFiles.length === 0 && !content) return;
  if (pendingFiles.length === 0) {
    els.messageInput.value = "";
    try {
      await sendMessage(content, []);
    } catch (error) {
      addEvent(state.activeRunId || `error-${Date.now()}`, { type: "error", summary: error.message });
      setStatus("出错", false);
    }
    return;
  }

  // 逐个上传附件
  els.runStatus.textContent = "上传附件中…";
  const filePaths = [];
  for (const f of pendingFiles) {
    const formData = new FormData();
    formData.append("file", f);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: formData });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      filePaths.push(data.file_path);
    } catch (err) {
      setStatus("出错", false);
      addEvent(state.activeRunId || `error-${Date.now()}`, { type: "error", summary: `文件上传失败: ${err.message}` });
      return;
    }
  }

  els.messageInput.value = "";
  renderAttachments([]);
  try {
    await sendMessage(content, filePaths);
  } catch (error) {
    addEvent(state.activeRunId || `error-${Date.now()}`, { type: "error", summary: error.message });
    setStatus("出错", false);
  }
});

// 发送按钮直接 click 处理：运行中 → 停止；就绪 → 触发表单提交
els.sendBtn.addEventListener("click", (event) => {
  if (state.sending && !state.stopRequested) {
    event.preventDefault();
    event.stopPropagation();
    stopCurrentRun("正在停止");
  }
  // 非运行状态：不做处理，让事件冒泡到 form submit
});
els.messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.composer.requestSubmit();
  }
});

// ============================================================================
//  文件附件：拖拽 + 选择
// ============================================================================

state.pendingFiles = [];
const fileInput = document.getElementById("fileInput");
const attachBtn = document.getElementById("attachBtn");
const dropZone = document.getElementById("dropZone");
const attachmentsPreview = document.getElementById("attachmentsPreview");

attachBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) {
    state.pendingFiles.push(...Array.from(fileInput.files));
    fileInput.value = "";
    renderAttachments(state.pendingFiles);
  }
});

// 拖拽事件
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drop-active");
});
dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drop-active");
});
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drop-active");
  if (e.dataTransfer.files.length) {
    const files = Array.from(e.dataTransfer.files).filter(
      (f) => /\.(jpg|jpeg|png|bmp|pdf)$/i.test(f.name)
    );
    if (files.length) {
      state.pendingFiles.push(...files);
      renderAttachments(state.pendingFiles);
    }
  }
});

function renderAttachments(files) {
  if (!files.length) {
    attachmentsPreview.hidden = true;
    attachmentsPreview.innerHTML = "";
    return;
  }
  attachmentsPreview.hidden = false;
  attachmentsPreview.innerHTML = files.map((f, i) => `
    <span class="attachment-tag">
      <span class="attachment-icon">${/\.pdf$/i.test(f.name) ? "📄" : "🖼️"}</span>
      <span class="attachment-name">${escHtml(f.name)}</span>
      <button type="button" class="attachment-remove" data-index="${i}">&times;</button>
    </span>
  `).join("");

  attachmentsPreview.querySelectorAll(".attachment-remove").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = parseInt(btn.dataset.index);
      state.pendingFiles.splice(idx, 1);
      renderAttachments(state.pendingFiles);
    });
  });
}

function escHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

(async function bootstrap() {
  try {
    const response = await api("/api/auth/me");
    await showApp(await response.json());
  } catch {
    showAuth("login");
  }
})();
