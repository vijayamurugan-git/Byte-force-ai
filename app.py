"""
Streamlit UI for the Multi-Agent Research Pipeline
====================================================
Agents:
  Orchestrator → fetcher_agent → analyzer_agent → critic_agent → citation_agent
"""

import asyncio
import copy
import os
import time
from pathlib import Path

import certifi
# Ensure Python uses the bundled, up-to-date CA certificates
os.environ["SSL_CERT_FILE"] = certifi.where()

import streamlit as st
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ── Load API key ──────────────────────────────────────────────────────────────
load_dotenv(Path(__file__).parent / "my_agent" / ".env")
load_dotenv()
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass  # Running locally — API key loaded from .env above

from my_agent.agent import root_agent, NOTES_DIR, BIB_FILE, DEADLINES_FILE

# ── App config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent Research Pipeline",
    page_icon="🤖",
    layout="wide",
)

APP_NAME = "research_app"
USER_ID = "local_user"
# Ordered by preference; app tries each in turn on 503/404/timeout
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]
MAX_RETRIES = 1          # fail fast — 1 retry then next model
RETRY_BASE_DELAY = 1.0   # 1 second wait

# Map internal agent names → friendly display labels + colours
AGENT_LABELS = {
    "research_orchestrator": ("🧠 Orchestrator", "#6C63FF"),
    "fetcher_agent":         ("🔍 Fetcher",       "#00BFA5"),
    "analyzer_agent":        ("📝 Analyzer",      "#FF7043"),
    "critic_agent":          ("⚖️ Critic",        "#FFA000"),
    "citation_agent":        ("📚 Citation Mgr",  "#29B6F6"),
}


# ── Runner cache (one per model) ──────────────────────────────────────────────
def get_runner(model_name: str) -> Runner:
    runners = st.session_state.setdefault("runners", {})
    if model_name not in runners:
        agent_copy = copy.deepcopy(root_agent)
        agent_copy.model = model_name
        runners[model_name] = Runner(
            agent=agent_copy,
            app_name=APP_NAME,
            session_service=st.session_state.session_service,
        )
    return runners[model_name]


# ── Streaming runner ──────────────────────────────────────────────────────────
async def _stream(model_name: str, session_id: str, prompt: str, placeholder, status_box) -> str:
    runner = get_runner(model_name)
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    accumulated = ""

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        # Show which agent is currently active
        author = getattr(event, "author", None)
        if author and author in AGENT_LABELS:
            label, color = AGENT_LABELS[author]
            status_box.markdown(
                f"<span style='color:{color};font-weight:bold'>{label} is working…</span>",
                unsafe_allow_html=True,
            )

        if event.content and event.content.parts:
            chunk = "".join(p.text for p in event.content.parts if p.text)
            if chunk:
                accumulated = chunk if event.is_final_response() else accumulated + chunk
                placeholder.markdown(accumulated + "▌")

    placeholder.markdown(accumulated or "Done! Check your saved notes in the sidebar.")
    status_box.empty()
    return accumulated


def run_agent(prompt: str, placeholder, status_box) -> str:
    last_err = None
    for model in FALLBACK_MODELS:
        for attempt in range(MAX_RETRIES):
            try:
                return asyncio.run(
                    asyncio.wait_for(
                        _stream(model, st.session_state.session_id, prompt, placeholder, status_box),
                        timeout=30.0,
                    )
                )
            except Exception as e:
                last_err = e
                err_str = str(e)
                is_503 = "503" in err_str or "UNAVAILABLE" in err_str
                is_429 = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                is_404 = "404" in err_str or "NOT_FOUND" in err_str

                if is_404:
                    # Model gone — skip remaining retries for this model
                    placeholder.caption(f"⚠️ `{model}` not available, trying next model…")
                    break

                if is_429:
                    # Rate limit hit on this model — rotate immediately to next model
                    placeholder.caption(f"⏳ `{model}` rate-limited (429), switching model…")
                    break

                if is_503 and attempt < MAX_RETRIES - 1:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    placeholder.caption(
                        f"⏳ `{model}` is busy (503). Retrying in {delay:.0f}s "
                        f"(attempt {attempt + 2}/{MAX_RETRIES})…"
                    )
                    time.sleep(delay)
                    continue

                # Any other error or last retry — try next model
                placeholder.caption(f"⚠️ `{model}` failed, trying next model…")
                break

    raise last_err


# ── Session init ──────────────────────────────────────────────────────────────
if "session_service" not in st.session_state:
    st.session_state.session_service = InMemorySessionService()
    st.session_state.session_id = "streamlit_session_1"
    asyncio.run(
        st.session_state.session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=st.session_state.session_id,
        )
    )

if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔑 API Key (Optional)")
    user_api_key = st.text_input(
        "Use your own Gemini API key",
        type="password",
        placeholder="AIza...",
        help="Optional: enter your own Google AI Studio key to avoid shared rate limits.",
    )
    if user_api_key:
        if st.session_state.get("_custom_api_key") != user_api_key:
            st.session_state["_custom_api_key"] = user_api_key
            os.environ["GOOGLE_API_KEY"] = user_api_key
            os.environ["GEMINI_API_KEY"] = user_api_key
            st.session_state.pop("runners", None)  # Rebuild runners with new key
        st.caption("✅ Using your custom API key")

    st.divider()
    st.header("🤖 Agent Pipeline")

    # Visual pipeline diagram
    st.markdown(
        """
```
User Prompt
    │
    ▼
🧠 Orchestrator
    │
    ├──► 🔍 Fetcher Agent
    │       └─ searches arXiv
    │
    ├──► 📝 Analyzer Agent
    │       └─ writes Markdown notes
    │
    ├──► ⚖️ Critic Agent
    │       └─ scores & critiques
    │
    └──► 📚 Citation Manager
            ├─ saves .md notes
            ├─ updates references.bib
            └─ logs deadlines
```
        """
    )

    st.divider()
    st.header("📂 Saved Research Outputs")

    if st.button("🔄 Refresh Files"):
        st.rerun()

    st.subheader("📝 Study Notes")
    note_files = sorted(NOTES_DIR.glob("*.md"), reverse=True)
    if note_files:
        selected_note = st.selectbox(
            "Select a note to read:",
            note_files,
            format_func=lambda p: p.name,
        )
        if selected_note:
            with st.expander("📖 Preview Note", expanded=True):
                st.markdown(selected_note.read_text(encoding="utf-8"))
            st.download_button(
                label="⬇️ Download Note (.md)",
                data=selected_note.read_text(encoding="utf-8"),
                file_name=selected_note.name,
                mime="text/markdown",
            )
    else:
        st.caption("No notes saved yet. Ask the agent to research a topic!")

    st.divider()

    st.subheader("📚 BibTeX Citations")
    if BIB_FILE.exists() and BIB_FILE.stat().st_size > 0:
        bib_text = BIB_FILE.read_text(encoding="utf-8")
        st.download_button(
            label="⬇️ Download references.bib",
            data=bib_text,
            file_name="references.bib",
            mime="text/plain",
        )
        with st.expander("View BibTeX Entries"):
            st.code(bib_text, language="bibtex")
    else:
        st.caption("No BibTeX entries yet.")

    st.divider()

    st.subheader("📅 Deadlines")
    if DEADLINES_FILE.exists() and DEADLINES_FILE.stat().st_size > 0:
        with st.expander("View Logged Deadlines", expanded=True):
            st.markdown(DEADLINES_FILE.read_text(encoding="utf-8"))
    else:
        st.caption("No deadlines logged yet.")


# ── Main Chat Interface ───────────────────────────────────────────────────────
st.title("🤖 Multi-Agent Research Pipeline")
st.caption(
    "Powered by Google ADK & Gemini • "
    "Orchestrator → Fetcher → Analyzer → Critic → Citation Manager"
)

# Example prompts
with st.expander("💡 Example prompts", expanded=False):
    st.markdown(
        """
- `Find 3 recent papers on diffusion models for video generation`
- `Search arXiv for LLM multi-agent reasoning AND retrieval-augmented generation`
- `Research transformer efficiency techniques and score each paper`
- `List my saved notes`
        """
    )

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
COOLDOWN_SECONDS = 5.0
if prompt := st.chat_input("e.g., Find 2 papers on multi-agent reasoning and critique them"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    cache = st.session_state.setdefault("response_cache", {})
    cache_key = prompt.strip().lower()

    with st.chat_message("assistant"):
        status_box = st.empty()
        reply_placeholder = st.empty()

        if cache_key in cache:
            reply = cache[cache_key]
            reply_placeholder.markdown(reply)
            status_box.caption("⚡ Served from session cache (0 API calls)")
        else:
            last_req = st.session_state.get("_last_request_time", 0.0)
            elapsed = time.time() - last_req
            if elapsed < COOLDOWN_SECONDS:
                wait_for = COOLDOWN_SECONDS - elapsed
                reply_placeholder.caption(f"⏳ Rate-limit cooldown: waiting {wait_for:.1f}s…")
                time.sleep(wait_for)

            reply_placeholder.caption("🧠 Orchestrator is planning the pipeline…")
            try:
                reply = run_agent(prompt, reply_placeholder, status_box)
                st.session_state["_last_request_time"] = time.time()
                if reply:
                    cache[cache_key] = reply
            except Exception as e:
                err_text = str(e)
                if "429" in err_text or "RESOURCE_EXHAUSTED" in err_text:
                    reply = (
                        "⚠️ **Rate limit reached (429):** All fallback models are currently "
                        "rate-limited. Please wait a minute or enter your own Gemini API key "
                        "in the sidebar."
                    )
                else:
                    reply = f"⚠️ **Agent Error:** `{type(e).__name__}: {e}`"
                reply_placeholder.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
