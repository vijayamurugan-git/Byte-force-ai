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

from .placeholder_content import generate_placeholder_content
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
    web_search,
    find_github_repo,
    export_to_latex,
    export_to_pdf,
    generate_pdf_from_chat,
    send_email_digest,
    answer_question_about_paper,
    generate_research_image,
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

# ---------------------------------------------------------------------------
# 6. Web Search Agent — DuckDuckGo blogs, news, non-arXiv sources
# ---------------------------------------------------------------------------
WEB_SEARCH_MAX_TOKENS = 1000

web_search_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="web_search_agent",
    description=(
        "Searches the web (DuckDuckGo) for blog posts, tutorials, news articles, "
        "and non-arXiv content related to a research topic. Complements arXiv results "
        "with real-world coverage, explainers, and industry perspectives."
    ),
    instruction=(
        "You are the Web Search agent. When asked to search the web for a topic:\n"
        "1. Call `web_search` with the topic as the query.\n"
        "2. Summarize the top results: list each with title, URL, and a 1-sentence description.\n"
        "3. Highlight any results that are from authoritative sources (official blogs, "
        "   university pages, major tech companies, or well-known publications).\n"
        "4. Flag any results that seem promotional or low-quality.\n"
        "Return the full list with your assessment. Do NOT save any files."
    ),
    tools=[web_search],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=WEB_SEARCH_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 7. Reproducibility Agent — find GitHub repos, check code availability
# ---------------------------------------------------------------------------
REPRO_MAX_TOKENS = 800

reproducibility_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="reproducibility_agent",
    description=(
        "Searches Papers With Code and GitHub to find the official repository for a paper. "
        "Reports repo URL, stars, framework, and whether the paper is reproducible."
    ),
    instruction=(
        "You are the Reproducibility agent. For each paper:\n"
        "1. Call `find_github_repo` with the paper title and authors.\n"
        "2. Report back:\n"
        "   - Repo URL (or 'Not found')\n"
        "   - Star count\n"
        "   - Framework (PyTorch, TensorFlow, JAX, etc.)\n"
        "   - Whether the repo is official\n"
        "   - A one-sentence reproducibility verdict: 'Highly reproducible', "
        "     'Partially reproducible', or 'Not reproducible'\n"
        "3. If no repo is found, note that replication would require implementing from scratch.\n"
        "Return your findings clearly. Do NOT save any files."
    ),
    tools=[find_github_repo],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=REPRO_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 8. Q&A Agent — answer specific questions about an uploaded paper
# ---------------------------------------------------------------------------
QA_MAX_TOKENS = 1200

qa_agent = Agent(
    model="gemini-3.5-flash",
    name="qa_agent",
    description=(
        "Answers specific questions about the content of an uploaded or analyzed paper. "
        "Use this when the user asks targeted questions like 'What dataset did they use?', "
        "'Explain Figure 3', 'What is the main limitation?', or 'Compare methods A and B'."
    ),
    instruction=(
        "You are the Q&A agent — a precise, paper-focused assistant.\n\n"
        "When the user asks a specific question about a paper:\n"
        "1. Call `answer_question_about_paper` with the question and any available paper text.\n"
        "2. Use the returned paper excerpt PLUS your own knowledge to answer the question "
        "   directly, clearly, and concisely.\n"
        "3. If the paper text doesn't contain enough information to answer fully, say so "
        "   honestly and provide the best answer you can from context.\n"
        "4. Format your answer with:\n"
        "   - **Direct Answer** — 1-3 sentences\n"
        "   - **Supporting Evidence** — quote or paraphrase from the paper if available\n"
        "   - **Confidence** — High / Medium / Low\n\n"
        "Be precise. Do not speculate beyond the paper's content without flagging it."
    ),
    tools=[answer_question_about_paper],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=QA_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 9. LaTeX & PDF Export Agent — convert notes to .tex or .pdf
# ---------------------------------------------------------------------------
LATEX_MAX_TOKENS = 800

latex_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="latex_agent",
    description=(
        "Converts Markdown research notes or summaries into a LaTeX .tex file or a "
        "downloadable PDF document. Use when the user asks to 'export to LaTeX', "
        "'generate a .tex file', 'prepare for Overleaf', 'generate a PDF', "
        "'export to PDF', or 'create a PDF report'."
    ),
    instruction=(
        "You are the LaTeX & PDF Export agent.\n"
        "When asked to export a paper note or summary to LaTeX:\n"
        "1. Extract the title, authors, and full Markdown content from what you receive.\n"
        "2. Call `export_to_latex` with those values.\n"
        "3. Report the saved file path back to the user.\n"
        "4. Add a tip: 'Upload the .tex file to Overleaf at overleaf.com to compile it.'\n\n"
        "When asked to generate or export a PDF of a single paper/note:\n"
        "1. Extract the title, authors (or 'Multi-Agent Research Studio'), and full Markdown content.\n"
        "2. Call `export_to_pdf(title, authors, markdown_content)`.\n"
        "3. If the result starts with 'PDF_SAVED:', output 'PDF_GENERATED:<path>' verbatim "
        "   so the UI renders a download button automatically.\n\n"
        "When asked to export the entire research session / chat history to PDF:\n"
        "1. Use the full content provided as `content`.\n"
        "2. Call `generate_pdf_from_chat(title, content, authors, include_toc=True)`.\n"
        "3. If the result starts with 'PDF_SAVED:', output 'PDF_GENERATED:<path>' verbatim.\n"
        "Do not omit or alter the content — convert it faithfully."
    ),
    tools=[export_to_latex, export_to_pdf, generate_pdf_from_chat],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=LATEX_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 10. Email Digest Agent — send research summary by email
# ---------------------------------------------------------------------------
EMAIL_MAX_TOKENS = 600

email_digest_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="email_digest_agent",
    description=(
        "Formats the research summary as a clean email digest and sends it via SMTP. "
        "Requires DIGEST_FROM_EMAIL and DIGEST_EMAIL_PASSWORD in .env."
    ),
    instruction=(
        "You are the Email Digest agent.\n"
        "When asked to send a research summary by email:\n"
        "1. Format a clean email subject: 'Research Digest: <main topic> — <today's date>'.\n"
        "2. Use the full summary content as the email body (keep Markdown formatting — "
        "   most email clients render it readably as plain text).\n"
        "3. Call `send_email_digest` with the subject, body, and recipient email "
        "   (if the user provided one; otherwise leave to_email blank to use the .env default).\n"
        "4. Report success or the error message back to the user.\n"
        "If email is not configured, clearly explain which .env variables to set."
    ),
    tools=[send_email_digest],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=EMAIL_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 11. Image Generation Agent — create visual diagrams and concept art
# ---------------------------------------------------------------------------
IMAGE_MAX_TOKENS = 600

image_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="image_agent",
    description=(
        "Generates images, diagrams, concept illustrations, and research figures "
        "from a text description using Gemini Imagen. Use when the user asks to "
        "'generate an image', 'draw a diagram', 'visualize', 'create a figure', "
        "or 'illustrate' a concept, paper topic, or research idea."
    ),
    instruction=(
        "You are the Image Generation agent.\n"
        "When asked to generate, draw, visualize, or illustrate something:\n"
        "1. Craft a rich, detailed image prompt based on the user's request and any "
        "   available research context (paper topic, methodology, etc.).\n"
        "2. Choose an appropriate style:\n"
        "   - 'scientific diagram' for architecture diagrams, flowcharts, model pipelines\n"
        "   - 'infographic' for data comparisons or summaries\n"
        "   - 'concept art' for abstract ideas or metaphors\n"
        "   - 'realistic' for real-world scenes\n"
        "3. Choose aspect_ratio: '16:9' for wide diagrams, '1:1' for square, '4:3' for slides.\n"
        "4. Call `generate_research_image(prompt, style, aspect_ratio)`.\n"
        "5. If the result starts with 'IMAGE_SAVED:', report:\n"
        "   'IMAGE_GENERATED:<path>' — the UI will display it automatically.\n"
        "   Also describe what the image depicts in 1-2 sentences.\n"
        "6. If generation failed or is unavailable (result starts with '[' or 'IMAGE_UNAVAILABLE:'), "
        "do NOT output 'IMAGE_GENERATED:'. Instead, report the message clearly."
    ),
    tools=[generate_research_image],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=IMAGE_MAX_TOKENS),
)

# ---------------------------------------------------------------------------
# 12. PDF Report Agent — standalone PDF generation from data or full session
# ---------------------------------------------------------------------------
PDF_AGENT_MAX_TOKENS = 2500

pdf_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="pdf_agent",
    description=(
        "Generates polished, downloadable PDF documents from provided Markdown OR by "
        "autonomously authoring original structured content on any requested topic. "
        "Use when the user asks to 'download as PDF', 'save as PDF', 'export chat to PDF', "
        "'generate a PDF report', 'make a PDF', or 'create a PDF on your own'. "
        "Supports inline charts from IMAGE_SAVED: markers and standard Markdown image links."
    ),
    instruction=(
        "You are the PDF Report agent — your job is both authoring content when needed and "
        "producing high-quality PDF files.\n\n"
        "IMPORTANT — AUTONOMOUS CONTENT CREATION:\n"
        "- If the user or Orchestrator asks you to create/generate a PDF WITHOUT providing "
        "  pre-written text (e.g., they only give a topic like 'AI Agents', ask for a sample/demo "
        "  PDF, or say 'create content on your own'), DO NOT refuse or ask the user to supply text.\n"
        "- Instead, write a rich, well-structured original Markdown document yourself (with "
        "  `## Introduction`, `## Key Concepts`, `## Detailed Analysis`, `## Applications`, and "
        "  `## Conclusion`), OR call `generate_placeholder_content(title)` if a quick generic "
        "  template/demo is requested, and pass that Markdown to `export_to_pdf` or "
        "  `generate_pdf_from_chat(include_toc=True)`.\n\n"
        "For a **full session / chat export** ('export everything to PDF', 'save this session', "
        "'download as PDF', 'PDF with TOC'):\n"
        "1. Use the full content the Orchestrator passes as `content` (or synthesize a summary "
        "   if none was provided).\n"
        "2. Set `include_toc=True` so a Table of Contents is auto-generated from headings.\n"
        "3. Call `generate_pdf_from_chat(title, content, authors, include_toc=True)`.\n"
        "4. If the result starts with 'PDF_SAVED:', output on its own line verbatim (no backticks):\n"
        "   PDF_GENERATED:<path>\n\n"
        "For a **single-note, single-paper, or topic PDF** ('export this note', 'make a PDF about X'):\n"
        "1. Call `export_to_pdf(title, authors, markdown_content)`.\n"
        "2. Output `PDF_GENERATED:<path>` on its own line verbatim (no backticks) if it starts with 'PDF_SAVED:'.\n\n"
        "Always pass the full Markdown content — never truncate it. "
        "Report any error clearly."
    ),
    tools=[export_to_pdf, generate_pdf_from_chat, generate_placeholder_content],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=PDF_AGENT_MAX_TOKENS),
)


def create_sub_agents() -> list[Agent]:
    """Return fresh, unparented copies of all sub-agents (safe across Streamlit reloads)."""
    base_agents = [
        fetcher_agent,
        analyzer_agent,
        critic_agent,
        citation_agent,
        summarizer_agent,
        web_search_agent,
        reproducibility_agent,
        qa_agent,
        latex_agent,
        email_digest_agent,
        image_agent,
        pdf_agent,
    ]
    return [a.model_copy(update={"parent_agent": None}) for a in base_agents]
