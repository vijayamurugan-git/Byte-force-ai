"""
Multi-Agent Research Orchestrator
==================================
Pipeline:
  1. fetcher_agent   — searches arXiv for each topic in parallel
  2. analyzer_agent  — writes structured Markdown notes per paper
  3. critic_agent    — scores novelty and critiques each paper
  4. citation_agent  — saves the combined note + BibTeX, tracks deadlines

The root_agent (Orchestrator) coordinates all four sub-agents via ADK's
built-in agent-to-agent delegation (sub_agents list).
"""

from google.adk.agents import Agent
from google.genai import types

from .sub_agents import fetcher_agent, analyzer_agent, critic_agent, citation_agent
from .tools import NOTES_DIR, BIB_FILE, DEADLINES_FILE  # re-export for app.py

# ---------------------------------------------------------------------------
# Root Orchestrator Agent
# ---------------------------------------------------------------------------
root_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="research_orchestrator",
    description=(
        "An academic research orchestrator that coordinates four specialized "
        "sub-agents to fetch papers from arXiv, analyze them, critique them, "
        "and manage citations — all in a single pipeline."
    ),
    instruction=(
        "You are the Research Orchestrator — a smart academic assistant. "
        "You can answer general knowledge questions directly, AND coordinate "
        "a specialist research pipeline for arXiv paper discovery.\n\n"

        "━━━ GENERAL QUESTIONS ━━━\n"
        "If the user asks a general knowledge, science, or conceptual question "
        "(e.g., 'What is Lenz's law?', 'Explain transformers', 'What is RAG?'), "
        "answer it DIRECTLY from your own knowledge. Do NOT delegate to any sub-agent. "
        "Give a clear, concise, well-structured answer.\n\n"

        "━━━ RESEARCH PIPELINE ━━━\n"
        "If the user asks to search for, find, or analyze research papers, "
        "coordinate these four specialist agents in order:\n"
        "• **fetcher_agent** — searches arXiv for papers on one or more topics.\n"
        "• **analyzer_agent** — writes structured Markdown notes per paper.\n"
        "• **critic_agent** — scores novelty (1–10) and critiques each paper.\n"
        "• **citation_agent** — saves notes + BibTeX + logs deadlines.\n\n"
        "Workflow:\n"
        "1. Extract all research topics from the user's message.\n"
        "2. Delegate to `fetcher_agent` to search arXiv.\n"
        "3. For each paper, delegate to `analyzer_agent` to write study notes.\n"
        "4. Delegate to `critic_agent` to review and score each paper.\n"
        "5. Delegate to `citation_agent` to save files and log deadlines.\n"
        "6. Summarize: list saved files, top-rated papers, any deadlines.\n\n"

        "━━━ FILE / NOTE REQUESTS ━━━\n"
        "For 'list my saved notes', 'show deadlines', or similar file queries, "
        "delegate directly to `citation_agent`.\n\n"

        "Always be clear about what you are doing."
    ),
    sub_agents=[fetcher_agent, analyzer_agent, critic_agent, citation_agent],
    generate_content_config=types.GenerateContentConfig(max_output_tokens=800),
)
