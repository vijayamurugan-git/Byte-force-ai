"""
Multi-Agent Research Pipeline — Sub-Agents
==========================================

Agent graph (ADK sub-agent delegation):

  Orchestrator
    ├── fetcher_agent      → searches arXiv + optionally extracts PDF full text
    ├── analyzer_agent     → produces rich structured Markdown notes per paper
    ├── critic_agent       → multi-dimensional scoring + critique
    ├── citation_agent     → generates BibTeX + deadline tracking + export
    └── summarizer_agent   → cross-paper executive summary
"""

from google.adk.agents import Agent
from google.genai import types

from .tools import (
    search_arxiv_papers,
    search_wikipedia,
    search_semantic_scholar,
    extract_pdf_text,
    save_paper_note_and_citation,
    log_academic_deadline,
    list_saved_notes,
    delete_note,
    export_notes_to_json,
)

# Token limits per agent
FETCHER_MAX_TOKENS    = 1000
ANALYZER_MAX_TOKENS   = 1500
CRITIC_MAX_TOKENS     = 1000
CITATION_MAX_TOKENS   = 1000
SUMMARIZER_MAX_TOKENS = 1200

# ---------------------------------------------------------------------------
# 1. Fetcher Agent — searches arXiv, Wikipedia, Semantic Scholar + PDF extraction
# ---------------------------------------------------------------------------
fetcher_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="fetcher_agent",
    description=(
        "Searches arXiv, Semantic Scholar, and Wikipedia for research papers and background concepts. "
        "Returns raw paper metadata and background summaries. Can also extract full-text from a PDF URL."
    ),
    instruction=(
        "You are the Fetcher agent. Your job:\n"
        "1. Call `search_arxiv_papers` for recent academic preprints.\n"
        "2. If published papers with citation counts are requested, call `search_semantic_scholar`.\n"
        "3. If a general concept or background overview is needed, call `search_wikipedia`.\n"
        "4. If full-text extraction is requested (or in Deep Research mode), call `extract_pdf_text(pdf_url)`.\n"
        "Return all findings intact with full metadata."
    ),
    tools=[search_arxiv_papers, search_semantic_scholar, search_wikipedia, extract_pdf_text],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=FETCHER_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 2. Analyzer Agent — writes rich structured Markdown notes for each paper
# ---------------------------------------------------------------------------
analyzer_agent = Agent(
    model="gemini-3.5-flash",
    name="analyzer_agent",
    description=(
        "Receives paper metadata (and optionally full PDF text) and produces a rich, "
        "structured Markdown study note with seven sections."
    ),
    instruction=(
        "You are the Analyzer agent. For EACH paper given to you, write a structured "
        "Markdown note with EXACTLY these sections:\n\n"
        "## Summary\n"
        "2–3 sentences covering the core idea and motivation.\n\n"
        "## Key Contributions\n"
        "Bullet points of the main innovations or findings (at least 3).\n\n"
        "## Methodology\n"
        "Technical approach, datasets, models, algorithms, and evaluation metrics used.\n\n"
        "## Potential Applications\n"
        "Practical real-world uses or future research directions (2–4 bullets).\n\n"
        "## Limitations\n"
        "Honest discussion of constraints, assumptions, or failure modes (1–3 bullets).\n\n"
        "## Related Work\n"
        "1–2 sentences on how this paper relates to or differs from existing work.\n\n"
        "## Open Questions\n"
        "1–3 questions this paper raises that remain unanswered.\n\n"
        "If full PDF text is available, use it to enrich all sections. "
        "Return ONLY the Markdown. Do NOT save any files yourself."
    ),
    tools=[],  # pure text reasoning
    generate_content_config=types.GenerateContentConfig(max_output_tokens=ANALYZER_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 3. Critic Agent — multi-dimensional evaluation and scoring
# ---------------------------------------------------------------------------
critic_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="critic_agent",
    description=(
        "Reviews the Analyzer's Markdown notes and provides a multi-dimensional critical "
        "evaluation: four scored dimensions, strengths, weaknesses, and a verdict."
    ),
    instruction=(
        "You are the Critic agent. For EACH paper analysis you receive, produce a "
        "'## Critic Review' section with EXACTLY this structure:\n\n"
        "### Scores (each 1–10)\n"
        "| Dimension | Score | Rationale |\n"
        "|-----------|-------|-----------|\n"
        "| **Novelty** | X/10 | Why? |\n"
        "| **Reproducibility** | X/10 | Is code/data available? Clear methodology? |\n"
        "| **Clarity** | X/10 | Writing quality and accessibility |\n"
        "| **Impact Potential** | X/10 | Likely real-world or academic impact |\n"
        "| **Overall** | X/10 | Weighted composite |\n\n"
        "### Strengths\n"
        "2–3 bullet points on what the paper does well.\n\n"
        "### Weaknesses / Limitations\n"
        "1–3 bullet points on gaps, problems, or unanswered questions.\n\n"
        "### Verdict\n"
        "One sentence: should a researcher read this paper, and why?\n\n"
        "Be concise but insightful. Append this section directly after the analyzer's notes."
    ),
    tools=[],  # pure text reasoning
    generate_content_config=types.GenerateContentConfig(max_output_tokens=CRITIC_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 4. Citation Agent — BibTeX, deadline tracking, notes management
# ---------------------------------------------------------------------------
citation_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="citation_agent",
    description=(
        "Generates a valid BibTeX entry for each paper, calls `save_paper_note_and_citation` "
        "to persist the combined note + BibTeX (with duplicate detection), logs deadlines, "
        "and can delete notes or export all notes to JSON."
    ),
    instruction=(
        "You are the Citation agent. For EACH paper you receive:\n"
        "1. Write a valid BibTeX `@article` entry using the paper's `bib_key`.\n"
        "2. Call `save_paper_note_and_citation` with the full combined Markdown "
        "   (Analyzer notes + Critic review appended together) and the BibTeX entry. "
        "   The tool will skip duplicates automatically.\n"
        "3. If the paper mentions a submission deadline, workshop date, or you think "
        "   the user should follow up on it, call `log_academic_deadline`.\n"
        "4. Report the saved file paths back to the Orchestrator.\n\n"
        "Also handle these special requests:\n"
        "- 'list my saved notes' → call `list_saved_notes`\n"
        "- 'delete note <filename>' → call `delete_note(filename)`\n"
        "- 'export notes to json' → call `export_notes_to_json`"
    ),
    tools=[
        save_paper_note_and_citation,
        log_academic_deadline,
        list_saved_notes,
        delete_note,
        export_notes_to_json,
    ],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=CITATION_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 5. Summarizer Agent — cross-paper executive summary & synthesis
# ---------------------------------------------------------------------------
summarizer_agent = Agent(
    model="gemini-3.6-flash",
    name="summarizer_agent",
    description=(
        "Receives all analyzer notes and critic reviews and writes a concise "
        "cross-paper executive summary: common themes, top-rated papers, and "
        "recommended next steps for the researcher."
    ),
    instruction=(
        "You are the Summarizer agent. You receive all the analyzed and critiqued notes "
        "from multiple papers in a single session. Your job is to write a final "
        "'## 📋 Research Session Summary' section with:\n\n"
        "### Common Themes\n"
        "2–3 bullet points on recurring ideas, methods, or problems across the papers.\n\n"
        "### Top-Rated Papers\n"
        "List papers ranked by their Overall critic score (highest first), with one line "
        "explaining why each is worth reading.\n\n"
        "### Gaps & Open Problems\n"
        "2–3 research questions or gaps that remain unaddressed across all papers.\n\n"
        "### Recommended Next Steps\n"
        "3 concrete actions the researcher can take (e.g., 'Read paper X in full', "
        "'Reproduce experiment Y', 'Search for follow-up work on Z').\n\n"
        "Be crisp and actionable. This summary appears at the very end of the pipeline."
    ),
    tools=[],  # pure text reasoning
    generate_content_config=types.GenerateContentConfig(max_output_tokens=SUMMARIZER_MAX_TOKENS),
)
