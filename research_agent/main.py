import os
import re
import datetime
from pathlib import Path
import arxiv
from google import genai
from dotenv import load_dotenv

# 1. Load API key from .env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file!")

# 2. Initialize the Gemini client
client = genai.Client(api_key=api_key)

# 3. Define output paths (auto-created when the script runs)
NOTES_DIR = Path("./notes")
NOTES_DIR.mkdir(exist_ok=True)
BIB_FILE = Path("references.bib")
DEADLINES_FILE = Path("deadlines.md")


def fetch_arxiv_papers(topic: str, max_results: int = 2) -> list[dict]:
    """Fetch recent papers from arXiv based on a topic."""
    print(f"\n🔍 Searching arXiv for: '{topic}'...")
    search = arxiv.Search(
        query=topic,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    papers = []
    arxiv_client = arxiv.Client()

    for result in arxiv_client.results(search):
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
                "summary": result.summary.strip().replace("\n", " "),
                "pdf_url": result.pdf_url,
            }
        )
    print(f"✅ Found {len(papers)} papers.")
    return papers


def analyze_paper_with_gemini(paper: dict) -> dict:
    """Use Gemini to generate Markdown notes, BibTeX, and deadline items."""
    print(f"🤖 Analyzing: '{paper['title'][:50]}...'")
    prompt = f"""
    You are an expert academic research assistant. Analyze this research paper:

    Title: {paper['title']}
    Authors: {', '.join(paper['authors'])}
    Published Date: {paper['published']}
    Abstract: {paper['summary']}

    Perform these 3 tasks:
    TASK 1: Generate a structured Markdown Note with:
    - **Summary**: 2-3 sentence core overview.
    - **Key Contributions**: Bullet points of main innovations/findings.
    - **Methodology**: Technical approach used.
    - **Potential Applications**: Practical uses.

    TASK 2: Generate a standard BibTeX entry using citation key `{paper['bib_key']}`.

    TASK 3: Extract any explicit deadlines or follow-up dates (YYYY-MM-DD), or write "None".

    Respond strictly using these exact separators:
    ===MARKDOWN_NOTE===
    (Markdown note here)
    ===BIBTEX===
    (Raw BibTeX entry here)
    ===DEADLINES===
    (Deadlines or "None")
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt,
    )
    text = response.text or ""

    md_note, bibtex, deadlines = "", "", ""
    if "===MARKDOWN_NOTE===" in text and "===BIBTEX===" in text:
        parts = text.split("===MARKDOWN_NOTE===")[1].split("===BIBTEX===")
        md_note = parts[0].strip()
        if "===DEADLINES===" in parts[1]:
            bib_and_dead = parts[1].split("===DEADLINES===")
            bibtex = bib_and_dead[0].strip()
            deadlines = bib_and_dead[1].strip()
        else:
            bibtex = parts[1].strip()

    return {"md_note": md_note, "bibtex": bibtex, "deadlines": deadlines}


def save_outputs(paper: dict, analysis: dict):
    """Save Markdown note, append BibTeX, and log any deadlines."""
    safe_title = re.sub(r"[^\w\-_\. ]", "_", paper["title"])[:50].strip()
    note_path = NOTES_DIR / f"{paper['published']}_{safe_title}.md"

    content = (
        f"# {paper['title']}\n\n"
        f"**Authors:** {', '.join(paper['authors'])}\n"
        f"**Published:** {paper['published']}\n"
        f"**PDF:** [{paper['pdf_url']}]({paper['pdf_url']})\n"
        f"**BibTeX Key:** `{paper['bib_key']}`\n\n---\n\n"
        f"{analysis['md_note']}\n"
    )
    note_path.write_text(content, encoding="utf-8")
    print(f"📄 Saved Note: {note_path}")

    if analysis["bibtex"]:
        with open(BIB_FILE, "a", encoding="utf-8") as f:
            f.write(analysis["bibtex"] + "\n\n")
        print(f"📚 Updated: {BIB_FILE}")

    if (
        analysis["deadlines"]
        and "None" not in analysis["deadlines"]
        and "N/A" not in analysis["deadlines"]
    ):
        if not DEADLINES_FILE.exists():
            DEADLINES_FILE.write_text(
                "# 📅 Academic Deadlines & Action Items\n\n", encoding="utf-8"
            )
        with open(DEADLINES_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"### {paper['title']}\n{analysis['deadlines']}\n"
                f"*Logged: {datetime.date.today()}*\n\n---\n"
            )
        print(f"⏰ Updated: {DEADLINES_FILE}")


if __name__ == "__main__":
    topic_query = input(
        "Enter research topic (press Enter for 'LLM Multi-Agent Frameworks'): "
    ).strip()
    if not topic_query:
        topic_query = "LLM Multi-Agent Frameworks"

    papers = fetch_arxiv_papers(topic_query, max_results=2)
    for paper in papers:
        analysis = analyze_paper_with_gemini(paper)
        save_outputs(paper, analysis)

    print("\n🎉 Done! Check your notes/ folder and references.bib in VS Code.")