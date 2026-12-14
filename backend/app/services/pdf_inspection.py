"""Checks run on an uploaded PDF before it is accepted."""

import logging
from pathlib import Path

from pypdf import PasswordType, PdfReader

from app.core.errors import InvalidInputError, UnsupportedMediaTypeError

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"


def check_pdf_signature(head: bytes) -> None:
    """The PDF header must appear within the first 1024 bytes (readers tolerate leading junk up to that)."""
    if PDF_MAGIC not in head[:1024]:
        raise UnsupportedMediaTypeError("The file is not a PDF")


def count_pdf_pages(path: Path, max_pages: int) -> int:
    """Open the PDF and count its pages. Rejects corrupt, password-protected, empty and oversized files."""
    try:
        reader = PdfReader(path, strict=False)
        if reader.is_encrypted:
            # Owner-password-only PDFs (printing/copy restrictions) open with an empty password.
            if reader.decrypt("") == PasswordType.NOT_DECRYPTED:
                raise InvalidInputError("Password-protected PDFs aren't supported; remove the password and retry")
        pages = len(reader.pages)
    except InvalidInputError:
        raise
    except Exception as exc:  # pypdf raises many exception types for malformed files
        logger.info("Rejected unreadable PDF: %s", exc)
        raise InvalidInputError("The PDF is damaged or can't be read") from exc
    if pages == 0:
        raise InvalidInputError("The PDF has no pages")
    if pages > max_pages:
        raise InvalidInputError(f"The PDF has {pages} pages; the limit is {max_pages}")
    return pages
