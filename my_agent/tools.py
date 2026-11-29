"""Shared tool functions used by all sub-agents."""

import datetime
import io
import json
import re
import time
import urllib.request
from pathlib import Path

import arxiv

# ── Paths (resolved relative to this file so they work anywhere) ──────────────
_MY_AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR       = _MY_AGENT_DIR.parent / "research_outputs"
NOTES_DIR      = BASE_DIR / "notes"
BIB_FILE       = BASE_DIR / "references.bib"
DEADLINES_FILE = BASE_DIR / "deadlines.md"

# Ensure output directories exist at import time
NOTES_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────
ARXIV_CACHE_TTL = 3600.0  # 1 hour

# Simple in-memory TTL cache for arXiv searches
_ARXIV_CACHE: dict[tuple[str, int], tuple[float, list[dict]]] = {}


# ---------------------------------------------------------------------------
# Fetcher tools
# ---------------------------------------------------------------------------

def search_arxiv_papers(topic: str, max_results: int = 2) -> list[dict]:
    """Searches arXiv for the most recent research papers on a given topic.

    Args:
        topic: The research subject or keywords to search for.
        max_results: Maximum number of papers to return (1–3).

    Returns:
        A list of dicts with title, authors, published, abstract, pdf_url, bib_key.
    """
    capped = min(max_results, 3)
    cache_key = (topic.strip().lower(), capped)
    now = time.time()
    if cache_key in _ARXIV_CACHE:
        ts, cached_papers = _ARXIV_CACHE[cache_key]
        if now - ts < ARXIV_CACHE_TTL:
            return cached_papers

    search = arxiv.Search(
        query=topic,
        max_results=capped,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    papers = []
    client = arxiv.Client()
    for result in client.results(search):
        paper_id = result.entry_id.split("/")[-1]
        year = result.published.year
        first_author = (
            result.authors[0].name.split()[-1].lower() if result.authors else "unknown"
        )
        bib_key = f"{first_author}{year}{paper_id.split('.')[0]}"
        abstract = result.summary.strip().replace("\n", " ")
        if len(abstract) > 600:
            abstract = abstract[:600].rsplit(" ", 1)[0] + "…"

        papers.append(
            {
                "id": paper_id,
                "bib_key": bib_key,
                "title": result.title.strip().replace("\n", " "),
                "authors": [a.name for a in result.authors[:5]],
                "published": result.published.strftime("%Y-%m-%d"),
                "abstract": abstract,
                "pdf_url": result.pdf_url,
            }
        )
    _ARXIV_CACHE[cache_key] = (now, papers)
    return papers


def extract_pdf_text(pdf_url: str, max_chars: int = 4000) -> str:
    """Downloads a PDF from arXiv and extracts its text using pypdf.

    Args:
        pdf_url: Direct URL to the paper's PDF.
        max_chars: Maximum number of characters to return.

    Returns:
        Extracted text string, or an error message if extraction fails.
    """
    try:
        from pypdf import PdfReader

        req = urllib.request.Request(
            pdf_url,
            headers={"User-Agent": "ResearchBot/1.0 (academic use)"},
        )
        with urllib.request.urlopen(req, timeout=20) as response:
            pdf_bytes = response.read()

        reader = PdfReader(io.BytesIO(pdf_bytes))
        text_parts = []
        total = 0
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
            total += len(page_text)
            if total >= max_chars:
                break

        full_text = "\n".join(text_parts)
        return full_text[:max_chars].strip()
    except Exception as exc:
        return f"[PDF extraction failed: {exc}]"


# ---------------------------------------------------------------------------
# Citation / Note tools
# ---------------------------------------------------------------------------

def save_paper_note_and_citation(
    title: str,
    authors: str,
    published_date: str,
    pdf_url: str,
    bib_key: str,
    markdown_notes: str,
    bibtex_entry: str,
) -> str:
    """Saves a structured Markdown study note and appends its BibTeX citation.

    Skips saving if the bib_key already exists in references.bib (duplicate guard).

    Args:
        title: Full title of the paper.
        authors: Comma-separated list of authors.
        published_date: Publication date (YYYY-MM-DD).
        pdf_url: Direct URL to the paper's PDF.
        bib_key: Unique BibTeX citation key.
        markdown_notes: Structured Markdown summary from the Analyzer agent.
        bibtex_entry: Formatted BibTeX citation block from the Citation agent.

    Returns:
        Confirmation message with the saved file paths, or a duplicate notice.
    """
    # Duplicate detection — skip if bib_key already exists in references.bib
    if BIB_FILE.exists():
        existing_bib = BIB_FILE.read_text(encoding="utf-8")
        if bib_key in existing_bib:
            return (
                f"⚠️ Duplicate skipped: `{bib_key}` already exists in {BIB_FILE}. "
                "No new file written."
            )

    safe_title = re.sub(r"[^\w\-_\. ]", "_", title)[:50].strip()
    note_path = NOTES_DIR / f"{published_date}_{safe_title}.md"
    content = (
        f"# {title}\n\n"
        f"**Authors:** {authors}\n"
        f"**Published:** {published_date}\n"
        f"**PDF:** [{pdf_url}]({pdf_url})\n"
        f"**BibTeX Key:** `{bib_key}`\n\n---\n\n"
        f"{markdown_notes}\n"
    )
    note_path.write_text(content, encoding="utf-8")

    with open(BIB_FILE, "a", encoding="utf-8") as f:
        f.write(bibtex_entry.strip() + "\n\n")

    return f"Saved note → {note_path}  |  Citation `{bib_key}` → {BIB_FILE}"


def log_academic_deadline(title: str, deadline_details: str) -> str:
    """Logs an academic deadline, conference date, or follow-up item to deadlines.md.

    Args:
        title: Name of the paper, conference, or action item.
        deadline_details: Date and description of the deadline.

    Returns:
        Confirmation message.
    """
    if not DEADLINES_FILE.exists():
        DEADLINES_FILE.write_text(
            "# 📅 Academic Deadlines & Action Items\n\n", encoding="utf-8"
        )

    with open(DEADLINES_FILE, "a", encoding="utf-8") as f:
        f.write(
            f"### {title}\n{deadline_details}\n"
            f"*Logged: {datetime.date.today()}*\n\n---\n"
        )
    return f"Logged deadline for '{title}' in {DEADLINES_FILE}."


def list_saved_notes() -> list[str]:
    """Returns a list of all saved Markdown note filenames (newest first).

    Returns:
        A list of filenames (not full paths) in the notes directory.
    """
    return [p.name for p in sorted(NOTES_DIR.glob("*.md"), reverse=True)]


def delete_note(filename: str) -> str:
    """Deletes a saved note file by filename.

    Args:
        filename: The exact filename (e.g., '2026-11-25_MyPaper.md') to delete.

    Returns:
        Confirmation or error message.
    """
    note_path = NOTES_DIR / filename
    if not note_path.exists():
        return f"❌ Note '{filename}' not found."
    note_path.unlink()
    return f"🗑️ Deleted note: {filename}"


def export_notes_to_json() -> str:
    """Exports all saved notes to a JSON file for downstream use (Zotero, Notion, etc.).

    Returns:
        Path to the exported JSON file, or an error message.
    """
    notes = []
    for path in sorted(NOTES_DIR.glob("*.md"), reverse=True):
        content = path.read_text(encoding="utf-8")
        notes.append({"filename": path.name, "content": content})

    export_path = BASE_DIR / "notes_export.json"
    export_path.write_text(
        json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return f"✅ Exported {len(notes)} notes → {export_path}"
