import datetime
import re
from pathlib import Path
import arxiv
from google.adk.agents.llm_agent import Agent

# Output paths inside your project folder
BASE_DIR = Path(__file__).resolve().parent.parent / "research_outputs"
NOTES_DIR = BASE_DIR / "notes"
NOTES_DIR.mkdir(parents=True, exist_ok=True)
BIB_FILE = BASE_DIR / "references.bib"
DEADLINES_FILE = BASE_DIR / "deadlines.md"


def search_arxiv_papers(topic: str, max_results: int = 3) -> list[dict]:
    """Searches arXiv for recent research papers on a given topic.

    Args:
        topic: The research subject or keywords to search for.
        max_results: Maximum number of papers to return (keep between 1 and 5).

    Returns:
        A list of dictionaries containing each paper's title, authors,
        published date, abstract, PDF URL, and suggested BibTeX key.
    """
    search = arxiv.Search(
        query=topic,
        max_results=min(max_results, 5),
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    papers = []
    client = arxiv.Client()

    for result in client.results(search):
        paper_id = result.entry_id.split("/")[-1]
        year = result.published.year
        first_author = (
            result.authors[0].name.split()[-1].lower()
            if result.authors
            else "unknown"
        )
        bib_key = f"{first_author}{year}{paper_id.split('.')[0]}"

        papers.append(
            {
                "id": paper_id,
                "bib_key": bib_key,
                "title": result.title.strip().replace("\n", " "),
                "authors": [a.name for a in result.authors],
                "published": result.published.strftime("%Y-%m-%d"),
                "abstract": result.summary.strip().replace("\n", " "),
                "pdf_url": result.pdf_url,
            }
        )
    return papers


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

    Args:
        title: Full title of the paper.
        authors: Comma-separated list of authors.
        published_date: Publication date (YYYY-MM-DD).
        pdf_url: Direct URL to the paper's PDF.
        bib_key: Unique BibTeX citation key.
        markdown_notes: Structured summary, key contributions, and methodology.
        bibtex_entry: Formatted BibTeX citation block.

    Returns:
        Confirmation message with the saved file paths.
    """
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

    return f"Saved note to {note_path} and appended citation `{bib_key}` to {BIB_FILE}."


def log_academic_deadline(title: str, deadline_details: str) -> str:
    """Logs an academic deadline, workshop date, or follow-up item to deadlines.md.

    Args:
        title: Name of the paper, conference, or task.
        deadline_details: Date and description of the deadline or action item.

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


root_agent = Agent(
    model="gemini-2.5-flash",
    name="research_assistant",
    description="An academic research agent that searches arXiv, writes structured Markdown notes, and manages BibTeX citations.",
    instruction=(
        "You are an expert academic research assistant. When asked to research a topic:\n"
        "1. Call `search_arxiv_papers` to retrieve recent papers.\n"
        "2. For each relevant paper, write structured Markdown notes (Summary, Key Contributions, Methodology, Potential Applications) and a valid BibTeX entry using its `bib_key`.\n"
        "3. Call `save_paper_note_and_citation` for each paper so the files are saved locally.\n"
        "4. If a paper mentions specific conference/submission deadlines or you want to track a reading deadline, call `log_academic_deadline`.\n"
        "5. Summarize what you found and list the saved file paths in your reply."
    ),
    tools=[
        search_arxiv_papers,
        save_paper_note_and_citation,
        log_academic_deadline,
    ],
)
