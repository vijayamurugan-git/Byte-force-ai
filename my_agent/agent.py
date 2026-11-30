"""
Multi-Agent Research Orchestrator
==================================
Pipeline:
  1. fetcher_agent    — searches arXiv (+ optional PDF extraction)
  2. analyzer_agent   — writes rich 7-section Markdown notes per paper
  3. critic_agent     — multi-dimensional scoring (Novelty / Reproducibility / Clarity / Impact)
  4. citation_agent   — saves notes + BibTeX + deadline tracking + JSON export
  5. summarizer_agent — cross-paper executive summary

The root_agent (Orchestrator) coordinates all five sub-agents via ADK's
built-in agent-to-agent delegation (sub_agents list).
"""

from google.adk.agents import Agent
from google.genai import types

from .sub_agents import (
    fetcher_agent,
    analyzer_agent,
    critic_agent,
    citation_agent,
    summarizer_agent,
)
from .tools import NOTES_DIR, BIB_FILE, DEADLINES_FILE  # re-export for app.py

ORCHESTRATOR_MAX_TOKENS = 1500

# ---------------------------------------------------------------------------
# Root Orchestrator Agent
# ---------------------------------------------------------------------------
root_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="research_orchestrator",
    description=(
        "An academic research orchestrator that coordinates five specialized "
        "sub-agents to fetch papers from arXiv, analyze them, critique them, "
        "manage citations, and produce a cross-paper executive summary."
    ),
    instruction=(
        "You are the Research Orchestrator — a smart academic assistant. "
        "You can answer general knowledge questions directly AND coordinate "
        "a specialist research pipeline for arXiv paper discovery.\n\n"

        "━━━ GENERAL QUESTIONS ━━━\n"
        "If the user asks a general knowledge, science, or conceptual question "
        "(e.g., 'What is Lenz's law?', 'Explain transformers', 'What is RAG?'), "
        "answer it DIRECTLY from your own knowledge. Do NOT delegate to any sub-agent. "
        "Give a clear, concise, well-structured answer.\n\n"

        "━━━ RESEARCH PIPELINE ━━━\n"
        "If the user asks to search for, find, or analyze research papers, "
        "coordinate these five specialist agents in order:\n"
        "• **fetcher_agent** — searches arXiv for papers; in Deep Research mode also "
        "  calls extract_pdf_text to get full-text content.\n"
        "• **analyzer_agent** — writes rich 7-section Markdown notes per paper "
        "  (Summary, Key Contributions, Methodology, Potential Applications, "
        "  Limitations, Related Work, Open Questions).\n"
        "• **critic_agent** — scores novelty, reproducibility, clarity, and impact "
        "  (each 1–10) and writes a verdict.\n"
        "• **citation_agent** — saves notes + BibTeX (skips duplicates), logs deadlines.\n"
        "• **summarizer_agent** — writes a cross-paper executive summary with themes, "
        "  rankings, gaps, and recommended next steps.\n\n"
        "Workflow:\n"
        "1. Extract all research topics from the user's message.\n"
        "2. Delegate to `fetcher_agent` to search arXiv.\n"
        "3. For each paper, delegate to `analyzer_agent` to write study notes.\n"
        "4. Delegate to `critic_agent` to score and critique each paper.\n"
        "5. Delegate to `citation_agent` to save files and log deadlines.\n"
        "6. Delegate to `summarizer_agent` with all notes for the executive summary.\n"
        "7. Present: saved files, the executive summary, top-rated papers, any deadlines.\n\n"

        "━━━ RESEARCH MODES & COMPARISONS ━━━\n"
        "• If the user asks for a 'Comparison Table' or [Comparison Mode]: ensure the "
        "  summarizer_agent outputs a structured Markdown table comparing the papers across: "
        "  | Paper | Method / Architecture | Dataset / Setup | Key Strengths | Limitations | Overall Score |\n"
        "• If the user asks for a 'Literature Review' or 'Survey' or [Survey Mode]: ensure the "
        "  summarizer_agent writes a formal, publishable Literature Review / Related Work section "
        "  synthesizing the papers chronologically and thematically with in-text citations.\n\n"
        "━━━ UPLOADED PAPER ━━━\n"
        "If the user's message contains [Uploaded paper text]: anywhere near the top, "
        "the text that follows IS the full content of a research paper the user has uploaded. "
        "DO NOT say you cannot access files. DO NOT ask the user to paste text. "
        "Extract the title and authors from the text if possible, skip arXiv fetching entirely, "
        "and pass the full extracted text DIRECTLY to analyzer_agent. "
        "Continue the rest of the pipeline (critic_agent → citation_agent → summarizer_agent) normally.\n\n"

        "━━━ FILE / NOTE REQUESTS ━━━\n"
        "For 'list my saved notes', 'delete note X', 'export notes to JSON', "
        "'show deadlines', or similar file queries, delegate directly to `citation_agent`.\n\n"

        "Always be clear about what you are doing and which agent is currently active."
    ),
    sub_agents=[
        fetcher_agent,
        analyzer_agent,
        critic_agent,
        citation_agent,
        summarizer_agent,
    ],
    generate_content_config=types.GenerateContentConfig(
        max_output_tokens=ORCHESTRATOR_MAX_TOKENS
    ),
)
