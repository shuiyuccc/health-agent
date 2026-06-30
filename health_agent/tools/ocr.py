"""
ocr_processor.py — OCR 引擎层
===============================
负责将 PDF / 图片文件中的体检报告文字提取出来。

流水线：
  1. 检测文件类型（图片 / PDF）
  2. PDF → 先用 PyMuPDF 直接提取文字（数字生成的 PDF）
           → 提取失败则渲染为图片后 EasyOCR 逐页识别（扫描件）
  3. 图片 → EasyOCR 识别
  4. 返回纯文本供 LLM 解析层使用
"""

import os
import re
from pathlib import Path

# ============================================================================
#  文件类型检测
# ============================================================================

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
PDF_EXTENSIONS = {".pdf"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB


def detect_file_type(file_path: str) -> str:
    """根据扩展名检测文件类型。

    Returns:
        "image" — 图片文件
        "pdf"   — PDF 文件
    """
    ext = Path(file_path).suffix.lower()
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    raise ValueError(f"不支持的文件类型: {ext}，支持的格式: .jpg, .jpeg, .png, .bmp, .pdf")


def validate_file(file_path: str) -> str | None:
    """校验文件是否可处理。返回错误信息，通过时返回 None。"""
    path = Path(file_path)
    if not path.exists():
        return f"文件不存在: {file_path}"
    if path.stat().st_size > MAX_FILE_SIZE:
        return f"文件过大（{path.stat().st_size / 1024 / 1024:.1f}MB），请上传 20MB 以内的文件"
    try:
        detect_file_type(file_path)
    except ValueError as e:
        return str(e)
    return None


# ============================================================================
#  PyMuPDF — PDF 文字直提
# ============================================================================

def _extract_pdf_text_pymupdf(file_path: str) -> str:
    """用 PyMuPDF 直接从 PDF 中提取文字（适用数字生成的 PDF）。

    如果 PDF 是扫描件（图片型），返回的文本可能很少或为空。
    """
    import fitz  # pymupdf

    doc = fitz.open(file_path)
    parts: list[str] = []
    for page in doc:
        text = page.get_text()
        if text:
            parts.append(text.strip())
    doc.close()
    return "\n".join(parts)


# ============================================================================
#  EasyOCR 引擎（懒加载单例）
# ============================================================================

_ocr_reader: object | None = None
_ocr_available: bool | None = None


def _check_easyocr() -> bool:
    """检测 EasyOCR 是否安装。"""
    global _ocr_available
    if _ocr_available is not None:
        return _ocr_available
    try:
        import easyocr  # noqa: F401
        _ocr_available = True
    except ImportError:
        _ocr_available = False
    return _ocr_available


def _get_ocr_reader():
    """获取 EasyOCR Reader 全局单例，首次调用时初始化（首次较慢，需下载模型）。"""
    global _ocr_reader
    if _ocr_reader is not None:
        return _ocr_reader
    if not _check_easyocr():
        raise RuntimeError("EasyOCR 未安装，请先执行 pip install easyocr")
    import easyocr

    _ocr_reader = easyocr.Reader(["ch_sim", "en"], gpu=False)
    return _ocr_reader


def _ocr_image(image_path: str) -> str:
    """用 EasyOCR 识别单张图片中的文字。

    返回按行拼接后的纯文本。
    """
    reader = _get_ocr_reader()
    result = reader.readtext(image_path)

    if not result:
        return ""

    lines: list[str] = []
    for (_bbox, text, _confidence) in result:
        if text and text.strip():
            lines.append(text.strip())
    return "\n".join(lines)


def _ocr_pdf(file_path: str) -> str:
    """逐页将 PDF 渲染为图片后用 EasyOCR 识别。"""
    import fitz

    doc = fitz.open(file_path)
    all_text: list[str] = []

    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(dpi=200)
        tmp_path = file_path + f".ocr_tmp_page_{page_num}.png"
        pix.save(tmp_path)

        try:
            text = _ocr_image(tmp_path)
            if text:
                all_text.append(f"--- 第 {page_num + 1} 页 ---\n{text}")
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    doc.close()
    return "\n".join(all_text)


# ============================================================================
#  统一入口
# ============================================================================

def process_file(file_path: str) -> dict:
    """统一文件处理入口。

    根据文件类型自动选择最优识别策略：
      - PDF: PyMuPDF 直提 → 文字不足时 EasyOCR 逐页识别
      - 图片: EasyOCR 识别

    Args:
        file_path: 文件路径（支持 PDF / JPG / PNG / BMP）

    Returns:
        dict: {
            "success": bool,
            "text": str,             # 识别的纯文本
            "method": str,           # 实际使用的方法
            "file_type": str,        # 文件类型（image / pdf）
            "error": str | None,     # 出错时的错误信息
        }
    """
    err = validate_file(file_path)
    if err:
        return {"success": False, "text": "", "method": "", "file_type": "", "error": err}

    file_type = detect_file_type(file_path)

    try:
        if file_type == "pdf":
            text = _extract_pdf_text_pymupdf(file_path)
            clean = re.sub(r"\s+", "", text)
            if len(clean) < 50:
                ocr_text = _ocr_pdf(file_path)
                return {
                    "success": True,
                    "text": ocr_text,
                    "method": "easyocr",
                    "file_type": file_type,
                    "error": None,
                }
            return {
                "success": True,
                "text": text,
                "method": "pymupdf",
                "file_type": file_type,
                "error": None,
            }

        text = _ocr_image(file_path)
        return {
            "success": True,
            "text": text,
            "method": "easyocr",
            "file_type": file_type,
            "error": None,
        }

    except Exception as e:
        return {
            "success": False,
            "text": "",
            "method": "",
            "file_type": file_type,
            "error": f"OCR 处理异常: {str(e)}",
        }
