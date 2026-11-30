"""Shared tool functions used by all sub-agents."""

import datetime
import io
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

import arxiv

# ── Paths (resolved relative to this file so they work anywhere) ──────────────
_MY_AGENT_DIR = Path(__file__).resolve().parent
BASE_DIR       = _MY_AGENT_DIR.parent / "research_outputs"
NOTES_DIR      = BASE_DIR / "notes"
BIB_FILE       = BASE_DIR / "references.bib"
DEADLINES_FILE = BASE_DIR / "deadlines.md"
CHATS_DB_FILE  = BASE_DIR / "chats.db"

# Ensure output directories exist at import time
NOTES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# SQLite Chat Persistence
# ---------------------------------------------------------------------------

def init_chat_db():
    """Initializes the SQLite database table for persistent chat sessions."""
    with sqlite3.connect(CHATS_DB_FILE) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chats (
                chat_id TEXT PRIMARY KEY,
                title TEXT,
                messages_json TEXT,
                updated_at REAL
            )
            """
        )
        conn.commit()


def save_chat_session(chat_id: str, title: str, messages: list[dict]):
    """Saves or updates a chat conversation in SQLite."""
    init_chat_db()
    with sqlite3.connect(CHATS_DB_FILE) as conn:
        conn.execute(
            """
            INSERT INTO chats (chat_id, title, messages_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                title = excluded.title,
                messages_json = excluded.messages_json,
                updated_at = excluded.updated_at
            """,
            (chat_id, title, json.dumps(messages), time.time()),
        )
        conn.commit()


def get_all_chat_sessions() -> list[dict]:
    """Retrieves all saved chat sessions ordered by newest first."""
    init_chat_db()
    with sqlite3.connect(CHATS_DB_FILE) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT chat_id, title, messages_json FROM chats ORDER BY updated_at DESC LIMIT 20")
        rows = cursor.fetchall()
        result = []
        for cid, title, msgs_json in rows:
            try:
                msgs = json.loads(msgs_json)
            except Exception:
                msgs = []
            result.append({"chat_id": cid, "title": title, "messages": msgs})
        return result


def delete_chat_session(chat_id: str):
    """Deletes a chat session from SQLite."""
    init_chat_db()
    with sqlite3.connect(CHATS_DB_FILE) as conn:
        conn.execute("DELETE FROM chats WHERE chat_id = ?", (chat_id,))
        conn.commit()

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
# Extra Research Source Tools (Wikipedia & Semantic Scholar)
# ---------------------------------------------------------------------------

def search_wikipedia(query: str, max_chars: int = 1500) -> str:
    """Searches Wikipedia for an overview/summary of a concept or topic.

    Args:
        query: Concept, keyword, or topic name to search.
        max_chars: Max characters to return.

    Returns:
        Summary text from Wikipedia, or a notice if not found.
    """
    try:
        encoded_query = urllib.parse.quote(query.strip())
        search_url = (
            f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded_query}&utf8=&format=json"
        )
        req = urllib.request.Request(
            search_url,
            headers={"User-Agent": "ResearchAssistantBot/1.0 (academic research)"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        search_results = data.get("query", {}).get("search", [])
        if not search_results:
            return f"No Wikipedia article found for '{query}'."

        first_title = search_results[0]["title"]
        encoded_title = urllib.parse.quote(first_title)
        summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"
        summary_req = urllib.request.Request(
            summary_url,
            headers={"User-Agent": "ResearchAssistantBot/1.0 (academic research)"},
        )
        with urllib.request.urlopen(summary_req, timeout=10) as s_resp:
            s_data = json.loads(s_resp.read().decode("utf-8"))

        title = s_data.get("title", first_title)
        extract = s_data.get("extract", "")
        url = s_data.get("content_urls", {}).get("desktop", {}).get("page", "")
        return f"### Wikipedia: {title}\n{extract}\n\n[Read more on Wikipedia]({url})"[:max_chars]
    except Exception as exc:
        return f"[Wikipedia search failed: {exc}]"


def search_semantic_scholar(query: str, limit: int = 2) -> list[dict]:
    """Searches Semantic Scholar for published papers, citation counts, and abstracts.

    Args:
        query: Search keywords or topic.
        limit: Number of papers to return (1–3).

    Returns:
        List of dicts with title, authors, year, citationCount, abstract, url.
    """
    try:
        capped_limit = min(limit, 3)
        encoded_query = urllib.parse.quote(query.strip())
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/search?query={encoded_query}"
            f"&limit={capped_limit}&fields=title,authors,year,citationCount,abstract,url"
        )
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ResearchAssistantBot/1.0 (academic research)"},
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        papers = []
        for item in data.get("data", []):
            authors = [a.get("name", "") for a in item.get("authors", [])[:4]]
            abstract = item.get("abstract") or ""
            if len(abstract) > 500:
                abstract = abstract[:500].rsplit(" ", 1)[0] + "…"
            papers.append(
                {
                    "title": item.get("title", ""),
                    "authors": authors,
                    "year": item.get("year", ""),
                    "citations": item.get("citationCount", 0),
                    "abstract": abstract,
                    "url": item.get("url", ""),
                }
            )
        return papers
    except Exception as exc:
        return [{"error": f"Semantic Scholar search failed: {exc}"}]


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
