"""Extract plain text from PDF, DOCX, and TXT uploads."""

from __future__ import annotations

import io
import re
from pathlib import Path

from PyPDF2 import PdfReader
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB = 200
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


class DocumentExtractionError(Exception):
    """Raised when a document cannot be read or is unsupported."""


def validate_filename(filename: str) -> str:
    if not filename:
        raise DocumentExtractionError("No filename provided.")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT."
        )
    return ext


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    if len(content) == 0:
        raise DocumentExtractionError("Uploaded file is empty.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise DocumentExtractionError(f"File exceeds the {MAX_FILE_SIZE_MB} MB size limit.")

    ext = validate_filename(filename)

    if ext == ".pdf":
        text = _extract_pdf(content)
    elif ext == ".docx":
        text = _extract_docx(content)
    else:
        text = _extract_txt(content)

    cleaned = _normalize_extracted_text(text)
    if not cleaned:
        raise DocumentExtractionError(
            "No readable text found in the document. "
            "Scanned PDFs may require OCR (not supported in this version)."
        )
    return cleaned


def _normalize_extracted_text(text: str) -> str:
    """Repair PDF line-wrap artifacts and collapse noisy whitespace."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _extract_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise DocumentExtractionError(f"Invalid or corrupted PDF: {exc}") from exc

    pages: list[str] = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            page_text = ""
        pages.append(page_text)
    return "\n".join(pages)


def _extract_docx(content: bytes) -> str:
    try:
        document = Document(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise DocumentExtractionError(f"Invalid or corrupted DOCX: {exc}") from exc

    paragraphs = [p.text for p in document.paragraphs if p.text and p.text.strip()]
    return "\n".join(paragraphs)


def _extract_txt(content: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentExtractionError("Unable to decode text file encoding.")
