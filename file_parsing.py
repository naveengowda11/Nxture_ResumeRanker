"""
file_parsing.py

Text extraction for PDF, DOCX, and TXT resumes, with defensive handling for:
  - corrupted / unreadable PDFs
  - scanned (image-only) PDFs that yield little or no extractable text
  - empty files
  - unsupported extensions

Every function returns a (text, warning) tuple instead of raising, so a
single bad upload doesn't take down a whole batch ranking request.
"""

import os

# Minimum extracted-character count below which we treat a PDF as likely
# scanned/image-based rather than genuinely short. This is a heuristic
# threshold, not a hard guarantee -- a very short one-page resume could
# still legitimately land near this boundary.
MIN_EXTRACTED_CHARS = 50


def extract_text(file_path: str):
    """
    Returns (text: str, warning: str | None).
    `text` is '' if extraction failed entirely; `warning` explains why.
    """
    if not os.path.exists(file_path):
        return "", "File not found on server."

    if os.path.getsize(file_path) == 0:
        return "", "Uploaded file is empty."

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return _extract_pdf(file_path)
    elif ext == ".docx":
        return _extract_docx(file_path)
    elif ext == ".txt":
        return _extract_txt(file_path)
    else:
        return "", f"Unsupported file type '{ext}'. Supported: .pdf, .docx, .txt"


def _extract_pdf(file_path: str):
    try:
        import PyPDF2
    except ImportError:
        return "", "PyPDF2 is not installed on the server."

    try:
        text = ""
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception:
                    return "", "PDF is password-protected and could not be read."
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text += page_text
    except Exception as e:
        return "", f"Could not read PDF (corrupted or unsupported format): {e}"

    if len(text.strip()) < MIN_EXTRACTED_CHARS:
        return text, (
            "Very little text could be extracted -- this PDF may be a "
            "scanned image without OCR text. Result may be inaccurate."
        )

    return text, None


def _extract_docx(file_path: str):
    try:
        import docx2txt
    except ImportError:
        return "", "docx2txt is not installed on the server."

    try:
        text = docx2txt.process(file_path) or ""
    except Exception as e:
        return "", f"Could not read DOCX (corrupted or unsupported format): {e}"

    if len(text.strip()) < MIN_EXTRACTED_CHARS:
        return text, "Very little text could be extracted from this DOCX file."

    return text, None


def _extract_txt(file_path: str):
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception as e:
        return "", f"Could not read TXT file: {e}"

    if len(text.strip()) < MIN_EXTRACTED_CHARS:
        return text, "File appears to be empty or contains very little text."

    return text, None
