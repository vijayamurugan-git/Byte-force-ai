"""
Central configuration for Multi-Agent Research Studio.
Import from here instead of scattering constants across files.
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent / "research_outputs"
NOTES_DIR     = BASE_DIR / "notes"
BIB_FILE      = BASE_DIR / "references.bib"
DEADLINES_FILE= BASE_DIR / "deadlines.md"

# ── App ───────────────────────────────────────────────────────────────────────
APP_NAME = "research_app"
USER_ID  = "local_user"

# ── Models ────────────────────────────────────────────────────────────────────
DEFAULT_MODEL  = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]

# ── Retry / Rate-limit ────────────────────────────────────────────────────────
MAX_RETRIES       = 1
RETRY_BASE_DELAY  = 1.0   # seconds
DEFAULT_COOLDOWN  = 5.0   # seconds between requests
DEFAULT_TIMEOUT   = 60.0  # seconds for a full pipeline run

# ── arXiv cache ───────────────────────────────────────────────────────────────
ARXIV_CACHE_TTL = 3600.0  # 1 hour

# ── Token limits (per agent) ─────────────────────────────────────────────────
ORCHESTRATOR_MAX_TOKENS = 1500
FETCHER_MAX_TOKENS      = 1000
ANALYZER_MAX_TOKENS     = 1500
CRITIC_MAX_TOKENS       = 1000
CITATION_MAX_TOKENS     = 1000
SUMMARIZER_MAX_TOKENS   = 1200
