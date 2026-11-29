"""
Multi-Agent Research Pipeline — Sub-Agents
==========================================

Agent graph (ADK sub-agent delegation):

  Orchestrator
    ├── fetcher_agent      → searches arXiv in parallel for 1-N topics
    ├── analyzer_agent     → produces structured Markdown notes per paper
    ├── critic_agent       → scores / critiques the analysis
    └── citation_agent     → generates BibTeX + deadline tracking
"""

from google.adk.agents import Agent
from google.genai import types

from .tools import (
    search_arxiv_papers,
    save_paper_note_and_citation,
    log_academic_deadline,
    list_saved_notes,
)

# ---------------------------------------------------------------------------
# 1. Fetcher Agent — searches arXiv for one or more topics
# ---------------------------------------------------------------------------
fetcher_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="fetcher_agent",
    description=(
        "Searches arXiv for recent papers on one or more research topics. "
        "Returns raw paper metadata (title, authors, abstract, PDF URL, bib_key)."
    ),
    instruction=(
        "You are the Fetcher agent. Your only job is to call `search_arxiv_papers` "
        "for every topic you receive. If multiple topics are given, call the tool "
        "once per topic and merge the results. Return ALL paper metadata exactly as "
        "returned by the tool — do NOT summarize or drop fields."
    ),
    tools=[search_arxiv_papers],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=600),
)

# ---------------------------------------------------------------------------
# 2. Analyzer Agent — writes structured Markdown notes for each paper
# ---------------------------------------------------------------------------
analyzer_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="analyzer_agent",
    description=(
        "Receives paper metadata and produces a rich, structured Markdown study note "
        "covering Summary, Key Contributions, Methodology, and Potential Applications."
    ),
    instruction=(
        "You are the Analyzer agent. For EACH paper given to you, write a structured "
        "Markdown note with these exact sections:\n"
        "## Summary\n2-3 sentences covering the core idea.\n"
        "## Key Contributions\nBullet points of the main innovations or findings.\n"
        "## Methodology\nTechnical approach, datasets, models, or algorithms used.\n"
        "## Potential Applications\nPractical real-world uses or future research directions.\n\n"
        "Return ONLY the Markdown. Do NOT save any files yourself."
    ),
    tools=[],  # pure text reasoning — no tools needed
    generate_content_config=types.GenerateContentConfig(max_output_tokens=800),
)

# ---------------------------------------------------------------------------
# 3. Critic Agent — evaluates and scores the Analyzer's notes
# ---------------------------------------------------------------------------
critic_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="critic_agent",
    description=(
        "Reviews the Analyzer's Markdown notes and provides a critical evaluation: "
        "novelty score (1-10), strengths, weaknesses, and a 1-sentence verdict."
    ),
    instruction=(
        "You are the Critic agent. For EACH paper analysis you receive:\n"
        "1. Assign a **Novelty Score** (1–10) based on the originality of the work.\n"
        "2. List **Strengths** (2–3 bullet points).\n"
        "3. List **Weaknesses or Limitations** (1–2 bullet points).\n"
        "4. Write a **Verdict** — one sentence on whether a researcher should read it.\n\n"
        "Format your output as a Markdown section '## Critic Review' that can be "
        "appended directly after the analyzer's notes. Be concise but insightful."
    ),
    tools=[],  # pure text reasoning
    generate_content_config=types.GenerateContentConfig(max_output_tokens=500),
)

# ---------------------------------------------------------------------------
# 4. Citation Agent — generates BibTeX and tracks deadlines
# ---------------------------------------------------------------------------
citation_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="citation_agent",
    description=(
        "Generates a valid BibTeX entry for each paper, calls `save_paper_note_and_citation` "
        "to persist the combined note + BibTeX, and logs any conference or submission "
        "deadlines via `log_academic_deadline`."
    ),
    instruction=(
        "You are the Citation agent. For EACH paper you receive:\n"
        "1. Write a valid BibTeX `@article` entry using the paper's `bib_key`.\n"
        "2. Call `save_paper_note_and_citation` with the full combined Markdown "
        "   (Analyzer notes + Critic review appended together) and the BibTeX entry.\n"
        "3. If the paper mentions a submission deadline, workshop date, or you think "
        "   the user should follow up on it, call `log_academic_deadline`.\n"
        "4. Report the saved file paths back to the Orchestrator.\n"
        "Also respond to `list_saved_notes` requests."
    ),
    tools=[save_paper_note_and_citation, log_academic_deadline, list_saved_notes],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=600),
)
