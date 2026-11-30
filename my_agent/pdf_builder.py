"""Utility module to build PDFs from title, authors, and markdown content.

Provides a simple wrapper `build_pdf` around the existing `export_to_pdf` tool
found in :pymod:`my_agent.tools`. The function returns the raw string output
from ``export_to_pdf`` (e.g. ``PDF_SAVED:/absolute/path/to/file.pdf``) which can
be forwarded to callers or users.
"""

from __future__ import annotations

# Local import of the shared PDF export function
from .tools import export_to_pdf


def build_pdf(title: str, authors: str, markdown_content: str) -> str:
    """Generate a PDF from the supplied information.

    Args:
        title: Document title.
        authors: Author line (e.g. "Jane Doe; Acme Corp").
        markdown_content: The body of the document in Markdown. Image placeholders
            of the form ``IMAGE_SAVED:/path/to.png`` are respected by the
            underlying ``export_to_pdf`` implementation.

    Returns:
        The string returned by :func:`export_to_pdf`, which on success looks
        like ``PDF_SAVED:/absolute/path/to/file.pdf``. If an error occurs the
        underlying function already returns a descriptive error string, which is
        propagated unchanged.
    """
    # Directly delegate to the shared exporter – any validation is handled
    # there. Keeping this thin wrapper ensures behaviour stays consistent.
    return export_to_pdf(title=title, authors=authors, markdown_content=markdown_content)
