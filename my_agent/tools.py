"""Shared tool functions used by all sub-agents."""

import base64
import datetime
import io
import json
import os
import re
import sqlite3
import time
import urllib.error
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
IMAGES_DIR     = BASE_DIR / "generated_images"

# Ensure output directories exist at import time
NOTES_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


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


# ---------------------------------------------------------------------------
# Web Search tool (DuckDuckGo HTML scrape — no API key needed)
# ---------------------------------------------------------------------------

def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Searches the web (DuckDuckGo) for blogs, news, and non-arXiv content.

    Args:
        query: Search keywords or topic.
        max_results: Number of results to return (1–8).

    Returns:
        List of dicts with title, url, and snippet.
    """
    try:
        capped = min(max_results, 8)
        encoded = urllib.parse.quote(query.strip())
        url = f"https://html.duckduckgo.com/html/?q={encoded}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (ResearchBot/2.0; academic use)"},
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        # Parse result blocks with simple regex
        titles   = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</span>', html, re.DOTALL)
        raw_urls = re.findall(r'class="result__url"[^>]*>(.*?)</a>', html)

        results = []
        for i in range(min(capped, len(titles))):
            title   = re.sub(r"<[^>]+>", "", titles[i]).strip()
            snippet = re.sub(r"<[^>]+>", "", snippets[i] if i < len(snippets) else "").strip()
            link    = raw_urls[i].strip() if i < len(raw_urls) else ""
            if title:
                results.append({"title": title, "url": link, "snippet": snippet})
        return results if results else [{"title": "No results", "url": "", "snippet": "Try a different query."}]
    except Exception as exc:
        return [{"error": f"Web search failed: {exc}"}]


# ---------------------------------------------------------------------------
# Reproducibility tool — find GitHub repo for a paper
# ---------------------------------------------------------------------------

def find_github_repo(paper_title: str, authors: str = "") -> dict:
    """Searches GitHub and Papers With Code for the official repo of a paper.

    Args:
        paper_title: Title of the paper.
        authors: Comma-separated author names (optional, improves precision).

    Returns:
        Dict with repo_url, stars, description, has_readme, has_requirements.
    """
    try:
        # Search Papers With Code API first
        encoded = urllib.parse.quote(paper_title.strip()[:100])
        pwc_url = f"https://paperswithcode.com/api/v1/search/?q={encoded}&items_per_page=1"
        req = urllib.request.Request(
            pwc_url,
            headers={"User-Agent": "ResearchBot/2.0 (academic use)"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        results = data.get("results", [])
        if results:
            paper = results[0]
            repos = paper.get("repositories", [])
            if repos:
                repo = repos[0]
                return {
                    "repo_url": repo.get("url", ""),
                    "stars": repo.get("stars", 0),
                    "description": repo.get("description", ""),
                    "framework": repo.get("framework", ""),
                    "source": "Papers With Code",
                    "is_official": repo.get("is_official", False),
                }

        # Fallback: GitHub code search
        gh_query = urllib.parse.quote(f"{paper_title[:60]} in:readme")
        gh_url = f"https://api.github.com/search/repositories?q={gh_query}&sort=stars&per_page=1"
        gh_req = urllib.request.Request(
            gh_url,
            headers={
                "User-Agent": "ResearchBot/2.0",
                "Accept": "application/vnd.github+json",
            },
        )
        with urllib.request.urlopen(gh_req, timeout=10) as resp:
            gh_data = json.loads(resp.read().decode("utf-8"))

        items = gh_data.get("items", [])
        if items:
            item = items[0]
            return {
                "repo_url": item.get("html_url", ""),
                "stars": item.get("stargazers_count", 0),
                "description": item.get("description", ""),
                "framework": "",
                "source": "GitHub search",
                "is_official": False,
            }

        return {"repo_url": "Not found", "stars": 0, "description": "No public repository found for this paper.", "source": "none"}
    except Exception as exc:
        return {"error": f"Repo search failed: {exc}"}


# ---------------------------------------------------------------------------
# LaTeX export tool
# ---------------------------------------------------------------------------

def export_to_latex(
    title: str,
    authors: str,
    markdown_content: str,
    bib_key: str = "",
) -> str:
    """Converts a Markdown research note into a LaTeX article fragment.

    Args:
        title: Paper title.
        authors: Comma-separated author names.
        markdown_content: The full Markdown note text.
        bib_key: BibTeX citation key (optional).

    Returns:
        Path to the saved .tex file.
    """
    LATEX_DIR = BASE_DIR / "latex_exports"
    LATEX_DIR.mkdir(parents=True, exist_ok=True)

    safe_title = re.sub(r"[^\w\-_ ]", "_", title)[:50].strip()
    tex_path = LATEX_DIR / f"{safe_title}.tex"

    # Convert basic Markdown → LaTeX
    def md_to_latex(text: str) -> str:
        # Headers
        text = re.sub(r"^## (.+)$",   r"\\subsection{\1}", text, flags=re.MULTILINE)
        text = re.sub(r"^### (.+)$",  r"\\subsubsection{\1}", text, flags=re.MULTILINE)
        text = re.sub(r"^# (.+)$",    r"\\section{\1}", text, flags=re.MULTILINE)
        # Bold / italic
        text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
        text = re.sub(r"\*(.+?)\*",      r"\\textit{\1}", text)
        # Bullet lists
        lines = text.split("\n")
        out, in_list = [], False
        for line in lines:
            if re.match(r"^[-•] (.+)", line):
                if not in_list:
                    out.append("\\begin{itemize}")
                    in_list = True
                out.append("  \\item " + re.sub(r"^[-•] ", "", line))
            else:
                if in_list:
                    out.append("\\end{itemize}")
                    in_list = False
                out.append(line)
        if in_list:
            out.append("\\end{itemize}")
        return "\n".join(out)

    body = md_to_latex(markdown_content)

    latex = rf"""\documentclass{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage{{hyperref}}
\usepackage{{enumitem}}
\usepackage{{geometry}}
\geometry{{margin=1in}}

\title{{{title}}}
\author{{{authors}}}
\date{{\today}}

\begin{{document}}
\maketitle

{body}

\end{{document}}
"""
    tex_path.write_text(latex, encoding="utf-8")
    return f"✅ LaTeX exported → {tex_path}"


# ---------------------------------------------------------------------------
# PDF export tool (fpdf2)
# ---------------------------------------------------------------------------

def _pdf_safe_text(text: str, max_word_len: int = 55) -> str:
    """Normalize Unicode text and break overlong tokens so fpdf2 never runs out of horizontal space."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u2022": "-",
        "\u2192": "->",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    latin = text.encode("latin-1", errors="ignore").decode("latin-1")

    # Break any unbroken word/URL/path longer than max_word_len so multi_cell can wrap it
    tokens = latin.split(" ")
    wrapped_tokens = []
    for tok in tokens:
        if len(tok) > max_word_len:
            wrapped_tokens.extend(
                tok[i : i + max_word_len] for i in range(0, len(tok), max_word_len)
            )
        else:
            wrapped_tokens.append(tok)
    return " ".join(wrapped_tokens)


def _pdf_write_line(pdf, height: float, text: str) -> None:
    """Reset X to the left margin and render text across the full effective page width."""
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, height, text)


def export_to_pdf(
    title: str,
    authors: str = "Multi-Agent Research Studio",
    markdown_content: str = "",
) -> str:
    """Converts Markdown research notes or summaries into a formatted PDF file.

    Args:
        title: Document title.
        authors: Author or subtitle line.
        markdown_content: Markdown text to render into the PDF.

    Returns:
        "PDF_SAVED:<absolute_path>" on success, or an error string.
    """
    try:
        from fpdf import FPDF
    except ImportError as exc:
        return f"[PDF generation failed: fpdf2 is not installed ({exc})]"

    title = (title or "Research Report").strip()
    authors = (authors or "Multi-Agent Research Studio").strip()

    pdf_dir = BASE_DIR / "pdf_exports"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    safe_title = re.sub(r"[^\w\-]+", "_", title).strip("_")[:50] or "research_report"
    pdf_path = pdf_dir / f"{safe_title}_{int(time.time())}.pdf"

    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title & metadata
    pdf.set_font("Helvetica", "B", 18)
    _pdf_write_line(pdf, 9, _pdf_safe_text(title))
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(90, 95, 110)
    _pdf_write_line(pdf, 6, _pdf_safe_text(f"{authors}  |  Generated {datetime.date.today()}"))
    pdf.set_text_color(20, 20, 20)
    pdf.ln(3)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(5)

    for raw_line in (markdown_content or "").splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue

        # Skip markdown code fences
        if line.startswith("```"):
            continue

        # Embed local image if referenced via IMAGE_SAVED/IMAGE_GENERATED token
        img_match = re.search(r"(?:IMAGE_SAVED|IMAGE_GENERATED):([^\s]+)", line)
        if img_match:
            img_file = Path(img_match.group(1).strip())
            if img_file.exists():
                try:
                    pdf.set_x(pdf.l_margin)
                    pdf.image(str(img_file), w=min(160, pdf.epw))
                    pdf.ln(4)
                except Exception:
                    pass
            continue

        # Embed local image referenced via standard Markdown: ![alt](path)
        md_img_match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
        if md_img_match:
            img_path_str = md_img_match.group(2).strip()
            img_file = Path(img_path_str)
            if img_file.exists():
                try:
                    alt_text = md_img_match.group(1) or ""
                    pdf.set_x(pdf.l_margin)
                    pdf.image(str(img_file), w=min(160, pdf.epw))
                    if alt_text:
                        pdf.set_font("Helvetica", "I", 9)
                        pdf.set_text_color(100, 100, 100)
                        _pdf_write_line(pdf, 5, _pdf_safe_text(alt_text))
                        pdf.set_text_color(20, 20, 20)
                    pdf.ln(4)
                except Exception:
                    pass
            continue

        clean = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        clean = re.sub(r"\*(.+?)\*", r"\1", clean)
        clean = _pdf_safe_text(clean)

        if line.startswith("### "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            _pdf_write_line(pdf, 6, clean[4:].strip())
        elif line.startswith("## "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 14)
            _pdf_write_line(pdf, 7, clean[3:].strip())
        elif line.startswith("# "):
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 16)
            _pdf_write_line(pdf, 8, clean[2:].strip())
        elif re.match(r"^[-*•]\s+", line):
            pdf.set_font("Helvetica", "", 11)
            bullet_text = re.sub(r"^[-*•]\s+", "- ", clean)
            _pdf_write_line(pdf, 6, bullet_text)
        elif line in ("---", "***"):
            pdf.ln(2)
            pdf.line(15, pdf.get_y(), 195, pdf.get_y())
            pdf.ln(3)
        else:
            pdf.set_font("Helvetica", "", 11)
            _pdf_write_line(pdf, 6, clean)

    pdf.output(str(pdf_path))
    return f"PDF_SAVED:{pdf_path}"


# ---------------------------------------------------------------------------
# PDF-from-chat export tool
# ---------------------------------------------------------------------------

def generate_pdf_from_chat(
    title: str,
    content: str,
    authors: str = "Multi-Agent Research Studio",
    include_toc: bool = False,
) -> str:
    """Generate a polished PDF from free-form Markdown content (e.g. a full research session).

    This is the high-level companion to `export_to_pdf`.  It pre-processes the
    content (cleans raw marker tokens, optionally prepends a table of contents)
    before handing off to the core PDF renderer.

    Args:
        title: Document title shown on the cover page.
        content: Markdown body — may contain headings, bullets, tables, and
                 IMAGE_SAVED:/path or ![alt](path) image references.
        authors: Author / subtitle line.
        include_toc: If True, a simple auto-generated Table of Contents (from
                     ## headings) is inserted after the cover block.

    Returns:
        "PDF_SAVED:<absolute_path>" on success, or an error string.
    """
    # Normalise marker tokens that the UI may have transformed already
    content = content.replace("IMAGE_GENERATED:", "IMAGE_SAVED:")
    content = content.replace("PDF_GENERATED:", "PDF_SAVED:")

    # Optional: build a lightweight table of contents from ## headings
    if include_toc:
        headings = re.findall(r"^#{1,3} (.+)$", content, flags=re.MULTILINE)
        if headings:
            toc_lines = ["## Table of Contents", ""]
            for h in headings:
                toc_lines.append(f"- {h.strip()}")
            toc_lines += ["", "---", ""]
            content = "\n".join(toc_lines) + content

    return export_to_pdf(title=title, authors=authors, markdown_content=content)


# ---------------------------------------------------------------------------
# Email digest tool (SMTP)
# ---------------------------------------------------------------------------

import os as _os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def send_email_digest(subject: str, body_markdown: str, to_email: str = "") -> str:
    """Sends the research summary as a formatted email digest.

    Reads SMTP credentials from environment variables:
      DIGEST_SMTP_HOST, DIGEST_SMTP_PORT, DIGEST_FROM_EMAIL, DIGEST_EMAIL_PASSWORD, DIGEST_TO_EMAIL.

    Args:
        subject: Email subject line.
        body_markdown: The full Markdown content to send.
        to_email: Recipient email (overrides DIGEST_TO_EMAIL env var).

    Returns:
        Confirmation message or error.
    """
    smtp_host  = _os.getenv("DIGEST_SMTP_HOST", "smtp.gmail.com")
    smtp_port  = int(_os.getenv("DIGEST_SMTP_PORT", "587"))
    from_email = _os.getenv("DIGEST_FROM_EMAIL", "")
    password   = _os.getenv("DIGEST_EMAIL_PASSWORD", "")
    recipient  = to_email or _os.getenv("DIGEST_TO_EMAIL", "")

    if not from_email or not password:
        return (
            "⚠️ Email not configured. Set DIGEST_FROM_EMAIL and DIGEST_EMAIL_PASSWORD "
            "in your .env file to enable email digests."
        )
    if not recipient:
        return "⚠️ No recipient email provided. Pass to_email or set DIGEST_TO_EMAIL in .env."

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = from_email
    msg["To"]      = recipient
    msg.attach(MIMEText(body_markdown, "plain", "utf-8"))

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
            server.ehlo()
            server.starttls()
            server.login(from_email, password)
            server.sendmail(from_email, recipient, msg.as_string())
        return f"✅ Email digest sent to {recipient} with subject: '{subject}'"
    except Exception as exc:
        return f"❌ Email send failed: {exc}"


# ---------------------------------------------------------------------------
# Q&A over uploaded paper text (stored in a simple session file)
# ---------------------------------------------------------------------------

def answer_question_about_paper(question: str, paper_text: str) -> str:
    """Directly answers a specific question about a provided paper text.

    This tool is a pass-through — the qa_agent calls it to signal it should
    use its own LLM reasoning on the paper_text rather than search externally.

    Args:
        question: The user's specific question about the paper.
        paper_text: The full or partial extracted text of the paper.

    Returns:
        A marker string; actual answer is generated by the agent's LLM.
    """
    # The qa_agent will use its own context window to answer;
    # this tool just confirms the inputs are well-formed.
    if not paper_text or len(paper_text) < 50:
        return "[QA] ⚠️ Paper text is too short or missing. Please upload a PDF first."
    if not question.strip():
        return "[QA] ⚠️ No question provided."
    # Return a structured prompt the agent will fill in
    return (
        f"[QA] Question: {question}\n\n"
        f"[QA] Paper excerpt ({len(paper_text)} chars):\n{paper_text[:8000]}"
    )


# ---------------------------------------------------------------------------
# Image Generation tool (Cloudflare Workers AI)
# ---------------------------------------------------------------------------

def _resolve_cloudflare_account_id(api_token: str) -> str:
    """Return CLOUDFLARE_ACCOUNT_ID from env or auto-discover it via Cloudflare API."""
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    if account_id:
        return account_id

    req = urllib.request.Request(
        "https://api.cloudflare.com/client/v4/accounts?per_page=1",
        headers={
            "Authorization": f"Bearer {api_token}",
            "User-Agent": "ResearchBot/2.0",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    accounts = data.get("result") or []
    if accounts and accounts[0].get("id"):
        account_id = str(accounts[0]["id"]).strip()
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = account_id
        return account_id
    return ""


def generate_research_image(
    prompt: str,
    style: str = "scientific diagram",
    aspect_ratio: str = "1:1",
) -> str:
    """Generates an image from a text prompt using Cloudflare Workers AI and saves it locally.

    Requires CLOUDFLARE_API_TOKEN in the environment (or Streamlit Secrets).
    CLOUDFLARE_ACCOUNT_ID is optional — if omitted, it is auto-discovered from
    the Cloudflare API when the token has Account read access. Optionally set
    CLOUDFLARE_IMAGE_MODEL (defaults to '@cf/black-forest-labs/flux-1-schnell').

    Args:
        prompt: Detailed description of the image to generate.
        style: Visual style hint, e.g. 'scientific diagram', 'flowchart',
               'concept art', 'infographic', 'realistic'.
        aspect_ratio: Hint for framing, e.g. '1:1', '4:3', '16:9'.

    Returns:
        A string with either:
          - "IMAGE_SAVED:<absolute_path>" when generation succeeds, or
          - An error message string starting with "[Image generation".
    """
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not api_token:
        return (
            "[Image generation unavailable: Set CLOUDFLARE_API_TOKEN "
            "in .env or Streamlit Secrets.]"
        )

    try:
        account_id = _resolve_cloudflare_account_id(api_token)
    except Exception as exc:
        return (
            f"[Image generation unavailable: Could not auto-detect CLOUDFLARE_ACCOUNT_ID ({exc}). "
            "Copy your Account ID from the Cloudflare dashboard URL (dash.cloudflare.com/<ACCOUNT_ID>) "
            "and set CLOUDFLARE_ACCOUNT_ID in .env or Streamlit Secrets.]"
        )

    if not account_id:
        return (
            "[Image generation unavailable: No Cloudflare account found for this token. "
            "Copy your Account ID from dash.cloudflare.com/<ACCOUNT_ID> and set CLOUDFLARE_ACCOUNT_ID.]"
        )

    model = os.environ.get(
        "CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell"
    ).strip()
    full_prompt = f"{style.strip().rstrip('.')}: {prompt.strip()}"
    if aspect_ratio and aspect_ratio != "1:1":
        full_prompt = f"{full_prompt} ({aspect_ratio} aspect ratio)"

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    payload = json.dumps({"prompt": full_prompt, "steps": 4}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
            "User-Agent": "ResearchBot/2.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read()

        if "application/json" in content_type:
            data = json.loads(raw.decode("utf-8"))
            if not data.get("success", True):
                errors = data.get("errors") or data
                return f"[Image generation failed: {errors}]"
            b64_img = (data.get("result") or {}).get("image", "")
            if not b64_img:
                return "[Image generation failed: No image returned by Cloudflare Workers AI.]"
            image_bytes = base64.b64decode(b64_img)
        else:
            image_bytes = raw

        if not image_bytes:
            return "[Image generation failed: Empty image response.]"

        timestamp = int(time.time())
        safe_name = re.sub(r"[^\w\-]", "_", prompt[:40]).strip("_") or "image"
        img_path = IMAGES_DIR / f"{timestamp}_{safe_name}.png"
        img_path.write_bytes(image_bytes)
        return f"IMAGE_SAVED:{img_path}"

    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:300]
        return f"[Image generation failed (HTTP {exc.code}): {err_body}]"
    except Exception as exc:
        return f"[Image generation failed: {exc}]"
