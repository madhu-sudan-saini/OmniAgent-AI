"""Document loading and extraction services."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from config.settings import Settings
from utils.helpers import format_bytes, truncate_text

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".docx"}


class DocumentService:
    """Handles uploaded document validation and text extraction."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def validate_upload(self, filename: str, size_bytes: int) -> None:
        """Validate file extension and size."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        if size_bytes > self.settings.max_upload_bytes:
            raise ValueError(
                f"File '{filename}' is too large ({format_bytes(size_bytes)}). "
                f"Limit is {self.settings.max_upload_mb} MB."
            )

    def extract_text(self, filename: str, data: bytes) -> str:
        """Extract text from supported file bytes."""
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            return self._extract_pdf(data)
        if ext in {".txt", ".md"}:
            return self._extract_text_file(data)
        if ext == ".csv":
            return self._extract_csv(data)
        if ext == ".docx":
            return self._extract_docx(data)
        raise ValueError(f"Unsupported file type: {ext}")

    def _extract_pdf(self, data: bytes) -> str:
        reader = PdfReader(io.BytesIO(data))
        pages: list[str] = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                logger.warning("PDF page %s extraction failed: %s", i, exc)
                text = ""
            if text.strip():
                pages.append(f"[Page {i}]\n{text.strip()}")
        return "\n\n".join(pages).strip()

    def _extract_text_file(self, data: bytes) -> str:
        for enc in ("utf-8", "utf-16", "latin-1"):
            try:
                return data.decode(enc).strip()
            except Exception:
                continue
        return data.decode("utf-8", errors="ignore").strip()

    def _extract_csv(self, data: bytes) -> str:
        text = self._extract_text_file(data)
        # Provide a small structured preview for LLM context.
        try:
            reader = csv.DictReader(io.StringIO(text))
            rows = list(reader)
            headers = reader.fieldnames or []
            preview_rows = rows[:20]
            lines = ["CSV Headers: " + ", ".join(headers), f"Row count (previewed total): {len(rows)}"]
            for idx, row in enumerate(preview_rows, start=1):
                compact = {k: (v[:80] + "..." if isinstance(v, str) and len(v) > 80 else v) for k, v in row.items()}
                lines.append(f"Row {idx}: {compact}")
            return "\n".join(lines)
        except Exception:
            return truncate_text(text, 8000)

    def _extract_docx(self, data: bytes) -> str:
        try:
            import docx  # type: ignore
        except Exception as exc:
            raise ValueError(
                "DOCX support requires python-docx. Add it to requirements or upload TXT/PDF."
            ) from exc
        document = docx.Document(io.BytesIO(data))
        parts = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        return "\n".join(parts)

    def build_document_context(self, files: list[dict[str, Any]], max_chars: int = 12000) -> str:
        """Combine extracted document texts into a single context block."""
        if not files:
            return ""
        blocks: list[str] = []
        remaining = max_chars
        for f in files:
            name = f.get("name", "unknown")
            text = str(f.get("text", "")).strip()
            if not text:
                continue
            header = f"### Document: {name}\n"
            snippet = text[: max(0, remaining - len(header))]
            blocks.append(header + snippet)
            remaining -= len(header) + len(snippet)
            if remaining <= 0:
                break
        combined = "\n\n".join(blocks).strip()
        return truncate_text(combined, max_chars)


def get_document_service(settings: Settings) -> DocumentService:
    """Convenience factory."""
    return DocumentService(settings)
