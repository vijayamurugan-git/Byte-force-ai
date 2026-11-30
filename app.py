"""
Streamlit UI for the Multi-Agent Research Pipeline
====================================================
Agents:
  Orchestrator → fetcher_agent → analyzer_agent → critic_agent
               → citation_agent → summarizer_agent
"""

import asyncio
import concurrent.futures
import copy
import io
import os
import time
from pathlib import Path

import certifi

# Ensure Python uses the bundled, up-to-date CA certificates
os.environ["SSL_CERT_FILE"] = certifi.where()
# Prevent LiteLLM from blocking on remote model cost map fetch at startup
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def _run_async(coro):
    """Run an async coroutine safely even if an event loop (e.g. uvloop) is running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

import streamlit as st
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ── Load API key(s) & Email secrets ───────────────────────────────────────────
load_dotenv(Path(__file__).parent / "my_agent" / ".env")
load_dotenv()

try:
    for _digest_var in (
        "DIGEST_SMTP_HOST",
        "DIGEST_SMTP_PORT",
        "DIGEST_FROM_EMAIL",
        "DIGEST_EMAIL_PASSWORD",
        "DIGEST_TO_EMAIL",
    ):
        if _digest_var in st.secrets and not os.environ.get(_digest_var):
            os.environ[_digest_var] = str(st.secrets[_digest_var])
except Exception:
    pass


def _parse_api_keys(raw) -> list[str]:
    """Parse a comma/newline-separated string or list into unique non-empty keys."""
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw]
    else:
        items = [part.strip() for chunk in str(raw).splitlines() for part in chunk.split(",")]
    seen: set[str] = set()
    keys: list[str] = []
    for k in items:
        if k and k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


def _is_openrouter_key(key: str) -> bool:
    """Return True when the key is an OpenRouter key (sk-or-...)."""
    return key.startswith("sk-or-")


def _get_configured_api_keys() -> list[str]:
    """Return all configured Gemini or OpenRouter API keys (custom sidebar keys take priority)."""
    custom = st.session_state.get("_custom_api_keys")
    if custom:
        return list(custom)

    keys: list[str] = []
    try:
        for secret_name in (
            "OPENROUTER_API_KEYS",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEYS",
            "GEMINI_API_KEY",
        ):
            if secret_name in st.secrets:
                keys.extend(_parse_api_keys(st.secrets[secret_name]))
    except Exception:
        pass  # Running locally — API key(s) loaded from .env below

    for env_name in (
        "OPENROUTER_API_KEYS",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEYS",
        "GEMINI_API_KEY",
    ):
        keys.extend(_parse_api_keys(os.environ.get(env_name)))

    return _parse_api_keys(keys)


def _apply_api_key(key: str) -> None:
    """Activate a Gemini or OpenRouter API key and reset cached runners if changed."""
    if not key:
        return
    if _is_openrouter_key(key):
        changed = (
            os.environ.get("OPENROUTER_API_KEY") != key
            or st.session_state.get("_active_provider") != "openrouter"
        )
        os.environ["OPENROUTER_API_KEY"] = key
        st.session_state["_active_provider"] = "openrouter"
    else:
        changed = (
            os.environ.get("GEMINI_API_KEY") != key
            or os.environ.get("GOOGLE_API_KEY") != key
            or st.session_state.get("_active_provider") != "gemini"
        )
        os.environ["GEMINI_API_KEY"] = key
        os.environ["GOOGLE_API_KEY"] = key
        st.session_state["_active_provider"] = "gemini"

    if changed:
        st.session_state.pop("runners", None)


_initial_keys = _get_configured_api_keys()
if _initial_keys:
    _active_idx = st.session_state.get("_active_key_idx", 0) % len(_initial_keys)
    _apply_api_key(_initial_keys[_active_idx])

from auth import init_db, logout_user, render_login_portal
from my_agent.tools import (
    NOTES_DIR,
    BIB_FILE,
    DEADLINES_FILE,
    CHATS_DB_FILE,
    save_chat_session,
    get_all_chat_sessions,
    delete_chat_session,
)

# ── App-level constants ───────────────────────────────────────────────────────
APP_NAME        = "research_app"
USER_ID         = "local_user"
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]
OPENROUTER_FALLBACK_MODELS = [
    "openrouter/google/gemini-2.5-flash",
    "openrouter/google/gemini-2.0-flash-001",
    "openrouter/meta-llama/llama-3.3-70b-instruct:free",
]
MAX_RETRIES      = 1
RETRY_BASE_DELAY = 1.0
DEFAULT_COOLDOWN = 5.0
DEFAULT_TIMEOUT  = 90.0

# ── App config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent Research Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Authentication gate ───────────────────────────────────────────────────────
init_db()
if "auth_user" not in st.session_state:
    render_login_portal()
    st.stop()


def _current_user_id() -> str:
    auth_user = st.session_state.get("auth_user")
    if auth_user and auth_user.get("username"):
        return auth_user["username"]
    return USER_ID

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.18) 0%, rgba(0, 191, 165, 0.14) 100%);
        border: 1px solid rgba(108, 99, 255, 0.3);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        background: linear-gradient(90deg, #8B85FF, #00E5C3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        font-size: 0.95rem;
        opacity: 0.85;
        margin: 0;
    }
    /* Pipeline pills */
    .agent-card {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.55rem 0.75rem;
        border-radius: 10px;
        margin-bottom: 0.45rem;
        background: rgba(255, 255, 255, 0.04);
        border-left: 4px solid var(--accent, #6C63FF);
        font-size: 0.86rem;
    }
    .agent-card strong { display: block; font-size: 0.88rem; }
    .agent-card span   { opacity: 0.75; font-size: 0.78rem; }
    /* Metric badges */
    .metric-row  { display: flex; gap: 0.75rem; margin-top: 0.9rem; flex-wrap: wrap; }
    .metric-pill {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 999px;
        padding: 0.28rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 500;
    }
    /* Quick prompt buttons */
    div.stButton > button          { border-radius: 10px; transition: all 0.15s ease-in-out; }
    div.stButton > button:hover    { border-color: #6C63FF; transform: translateY(-1px); }
    /* Note viewer */
    .note-preview {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
        font-size: 0.82rem;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Agent label map ───────────────────────────────────────────────────────────
AGENT_LABELS = {
    "research_orchestrator": ("🧠 Orchestrator",   "#6C63FF"),
    "fetcher_agent":          ("🔍 Fetcher",        "#00BFA5"),
    "web_search_agent":       ("🌐 Web Search",     "#26C6DA"),
    "analyzer_agent":         ("📝 Analyzer",       "#FF7043"),
    "critic_agent":           ("⚖️ Critic",         "#FFA000"),
    "reproducibility_agent":  ("🧪 Reproducibility","#66BB6A"),
    "citation_agent":         ("📚 Citation Mgr",   "#29B6F6"),
    "summarizer_agent":       ("🧵 Summarizer",     "#AB47BC"),
    "qa_agent":               ("💬 Q&A",            "#EC407A"),
    "latex_agent":            ("📄 LaTeX Export",   "#8D6E63"),
    "email_digest_agent":     ("📧 Email Digest",   "#42A5F5"),
}

PIPELINE_ORDER = [
    "fetcher_agent",
    "web_search_agent",
    "analyzer_agent",
    "critic_agent",
    "reproducibility_agent",
    "citation_agent",
    "summarizer_agent",
    "qa_agent",
    "latex_agent",
    "email_digest_agent",
]


# ── Runner cache (one per model) ──────────────────────────────────────────────
def _get_root_agent():
    try:
        from my_agent.agent import create_root_agent
        return create_root_agent()
    except Exception as exc:
        details = exc.errors() if hasattr(exc, "errors") else str(exc)
        raise RuntimeError(f"Failed to initialize research agent: {details}") from exc


def get_runner(model_name: str) -> Runner:
    runners = st.session_state.setdefault("runners", {})
    provider = st.session_state.get("_active_provider", "gemini")
    cache_key = f"{provider}:{model_name}"
    if cache_key not in runners:
        agent_copy = _get_root_agent()
        if provider == "openrouter":
            from google.adk.models.lite_llm import LiteLlm

            or_model = (
                model_name
                if model_name.startswith("openrouter/")
                else OPENROUTER_FALLBACK_MODELS[0]
            )
            agent_copy.model = LiteLlm(model=or_model)
            for sub in agent_copy.sub_agents:
                sub.model = LiteLlm(model=or_model)
        else:
            agent_copy.model = model_name
        runners[cache_key] = Runner(
            agent=agent_copy,
            app_name=APP_NAME,
            session_service=st.session_state.session_service,
        )
    return runners[cache_key]


# ── Streaming runner ──────────────────────────────────────────────────────────
async def _stream(
    model_name: str,
    session_id: str,
    prompt: str,
    placeholder,
    pipeline_status,
) -> str:
    runner = get_runner(model_name)
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    accumulated = ""
    seen_agents: list[str] = []

    async for event in runner.run_async(
        user_id=_current_user_id(),
        session_id=session_id,
        new_message=content,
    ):
        # Update pipeline status widget with current active agent
        author = getattr(event, "author", None)
        if author and author in AGENT_LABELS:
            label, color = AGENT_LABELS[author]
            if author not in seen_agents:
                seen_agents.append(author)
            # Build a step trail: ✅ done, 🔄 current, ⬜ pending
            steps_md = ""
            for step in PIPELINE_ORDER:
                lbl, clr = AGENT_LABELS[step]
                if step in seen_agents[:-1]:
                    steps_md += f"✅ {lbl}  \n"
                elif step == seen_agents[-1]:
                    steps_md += f"<span style='color:{clr}'>🔄 **{lbl} is working…**</span>  \n"
                else:
                    steps_md += f"⬜ {lbl}  \n"
            pipeline_status.markdown(steps_md, unsafe_allow_html=True)

        if event.content and event.content.parts:
            chunk = "".join(p.text for p in event.content.parts if p.text)
            if chunk:
                if event.is_final_response():
                    accumulated = chunk
                else:
                    accumulated += chunk
                # Show streaming cursor only while not final
                if not event.is_final_response():
                    placeholder.markdown(accumulated + "▌")

    # Clear streaming cursor and show final result
    placeholder.markdown(accumulated or "Done! Check your saved notes in the sidebar.")
    pipeline_status.empty()
    return accumulated


def run_agent(
    prompt: str,
    placeholder,
    pipeline_status,
    timeout: float = DEFAULT_TIMEOUT,
    models: list[str] | None = None,
) -> str:
    api_keys = _get_configured_api_keys() or [os.environ.get("GEMINI_API_KEY", "")]
    start_idx = st.session_state.get("_active_key_idx", 0) % len(api_keys)
    ordered_indices = [(start_idx + offset) % len(api_keys) for offset in range(len(api_keys))]

    last_err = None
    for key_pos, key_idx in enumerate(ordered_indices):
        _apply_api_key(api_keys[key_idx])
        st.session_state["_active_key_idx"] = key_idx
        has_more_keys = key_pos < len(ordered_indices) - 1

        for model in (models or FALLBACK_MODELS):
            for attempt in range(MAX_RETRIES):
                try:
                    # Initialize runner (including lazy LiteLLM import) before starting the timeout clock
                    get_runner(model)
                    return _run_async(
                        asyncio.wait_for(
                            _stream(
                                model,
                                st.session_state.session_id,
                                prompt,
                                placeholder,
                                pipeline_status,
                            ),
                            timeout=timeout,
                        )
                    )
                except Exception as e:
                    last_err = e
                    err_str = str(e)
                    is_auth_err = any(
                        tok in err_str
                        for tok in (
                            "401",
                            "403",
                            "UNAUTHENTICATED",
                            "PERMISSION_DENIED",
                            "CONSUMER_SUSPENDED",
                            "ACCOUNT_STATE_INVALID",
                            "API_KEY_INVALID",
                        )
                    )
                    is_503 = "503" in err_str or "UNAVAILABLE" in err_str
                    is_429 = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                    is_404 = "404" in err_str or "NOT_FOUND" in err_str

                    if is_auth_err:
                        # Auth/project errors apply to the whole key — skip remaining models on this key
                        break

                    if is_404:
                        placeholder.caption(f"⚠️ `{model}` not available, trying next model…")
                        break

                    if is_429:
                        placeholder.caption(f"⏳ `{model}` rate-limited (429), switching…")
                        break

                    if is_503 and attempt < MAX_RETRIES - 1:
                        delay = RETRY_BASE_DELAY * (2 ** attempt)
                        placeholder.caption(
                            f"⏳ `{model}` is busy (503). Retrying in {delay:.0f}s "
                            f"(attempt {attempt + 2}/{MAX_RETRIES})…"
                        )
                        time.sleep(delay)
                        continue

                    placeholder.caption(f"⚠️ `{model}` failed, trying next model…")
                    break

            # If key itself failed auth, stop trying other models on this key
            if last_err is not None and any(
                tok in str(last_err)
                for tok in (
                    "401",
                    "403",
                    "UNAUTHENTICATED",
                    "PERMISSION_DENIED",
                    "CONSUMER_SUSPENDED",
                    "ACCOUNT_STATE_INVALID",
                    "API_KEY_INVALID",
                )
            ):
                break

        if has_more_keys:
            placeholder.caption(
                f"🔄 Rotating to backup API key ({key_pos + 2}/{len(api_keys)})…"
            )

    # Guard: last_err could theoretically be None if all models silently skipped
    if last_err is not None:
        raise last_err
    raise RuntimeError("All fallback models and API keys failed with no recorded error.")


# ── Session init ──────────────────────────────────────────────────────────────
def _new_adk_session() -> str:
    """Create a fresh ADK session so old chat history doesn't consume tokens."""
    sid = f"session_{int(time.time() * 1000)}"
    _run_async(
        st.session_state.session_service.create_session(
            app_name=APP_NAME,
            user_id=_current_user_id(),
            session_id=sid,
        )
    )
    st.session_state.session_id = sid
    return sid


if "session_service" not in st.session_state:
    st.session_state.session_service = InMemorySessionService()
    _new_adk_session()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    try:
        st.session_state.chat_history = get_all_chat_sessions()
    except Exception:
        st.session_state.chat_history = []


def _archive_current_chat():
    """Save current conversation to SQLite and update session state."""
    msgs = st.session_state.get("messages", [])
    if msgs:
        first_user = next((m["content"] for m in msgs if m["role"] == "user"), "Chat")
        title = (first_user[:34] + "…") if len(first_user) > 34 else first_user
        chat_id = f"chat_{int(time.time() * 1000)}"
        try:
            save_chat_session(chat_id, title, list(msgs))
            st.session_state.chat_history = get_all_chat_sessions()
        except Exception:
            st.session_state.chat_history.insert(
                0, {"chat_id": chat_id, "title": title, "messages": list(msgs)}
            )
            st.session_state.chat_history = st.session_state.chat_history[:10]


def _extract_uploaded_pdf_text(uploaded_file) -> str:
    """Extract text from a user-uploaded PDF file using pypdf."""
    try:
        from pypdf import PdfReader
        # Reset file pointer in case it was read before
        uploaded_file.seek(0)
        reader = PdfReader(io.BytesIO(uploaded_file.read()))
        text_parts = []
        total = 0
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
            total += len(page_text)
            if total >= 12000:  # increased limit for richer analysis
                break
        full_text = "\n".join(text_parts)[:12000].strip()
        if not full_text:
            return "[PDF extraction failed: No readable text found. The PDF may be scanned/image-based.]"
        return full_text
    except Exception as exc:
        return f"[PDF extraction failed: {exc}]"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # ── Signed-in user & Logout
    _auth_user = st.session_state.get("auth_user", {})
    st.markdown(f"**👤 {_auth_user.get('username', 'User')}**")
    if _auth_user.get("email"):
        st.caption(_auth_user["email"])
    if st.button("🚪 Logout", key="logout_btn", use_container_width=True):
        logout_user()
        st.rerun()

    st.divider()
    # ── New Chat
    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        _archive_current_chat()
        st.session_state.messages = []
        _new_adk_session()
        st.rerun()

    st.divider()

    # ── Response mode
    response_mode = st.selectbox(
        "🎛️ Response Mode",
        [
            "Balanced",
            "Deep Research (arXiv + PDF)",
            "Literature Review / Survey",
            "Paper Comparison Table",
            "Fast & Concise",
        ],
        index=0,
        help=(
            "Balanced: standard 5-agent pipeline.\n"
            "Deep Research: extracts full PDF text for richer analysis.\n"
            "Literature Review: synthesizes all papers into a publication-ready survey section.\n"
            "Paper Comparison Table: formats outputs into an exhaustive side-by-side comparison matrix.\n"
            "Fast & Concise: short bullet-point answers."
        ),
    )

    # ── Model selector
    _is_or = st.session_state.get("_active_provider") == "openrouter"
    _model_options = (
        ["Auto (fallback chain)"] + OPENROUTER_FALLBACK_MODELS
        if _is_or
        else ["Auto (fallback chain)"] + FALLBACK_MODELS
    )
    selected_model_override = st.selectbox(
        "🤖 Preferred Model",
        _model_options,
        index=0,
        help="Pick a specific model or let the app auto-fallback on errors.",
    )

    st.divider()

    # ── Recent Chats (Persistent in SQLite)
    if st.session_state.chat_history:
        st.caption("💬 Recent Chats")
        for idx, chat in enumerate(st.session_state.chat_history[:10]):
            col_c1, col_c2 = st.columns([5, 1])
            with col_c1:
                if st.button(chat["title"], key=f"hist_{chat.get('chat_id', idx)}", use_container_width=True):
                    _archive_current_chat()
                    st.session_state.messages = list(chat["messages"])
                    st.rerun()
            with col_c2:
                if st.button("🗑️", key=f"del_hist_{chat.get('chat_id', idx)}", help="Delete chat"):
                    cid = chat.get("chat_id")
                    if cid:
                        delete_chat_session(cid)
                    st.session_state.chat_history = [
                        c for c in st.session_state.chat_history if c.get("chat_id") != cid
                    ]
                    st.rerun()

    # ── Saved Notes viewer
    saved_notes = sorted(NOTES_DIR.glob("*.md"), reverse=True)
    if saved_notes:
        st.divider()
        st.caption(f"📂 Saved Notes ({len(saved_notes)})")
        with st.expander("Browse notes", expanded=False):
            for note_path in saved_notes[:20]:
                col_name, col_btn = st.columns([3, 1])
                with col_name:
                    st.caption(note_path.stem[:40])
                with col_btn:
                    if st.button("👁️", key=f"view_{note_path.name}", help="Preview"):
                        st.session_state["preview_note"] = note_path.name
            if "preview_note" in st.session_state:
                pname = st.session_state["preview_note"]
                ppath = NOTES_DIR / pname
                if ppath.exists():
                    st.markdown("---")
                    st.markdown(f"**{pname}**")
                    st.markdown(ppath.read_text(encoding="utf-8"))

    # ── PDF Upload (sidebar fallback — works even if chat_input file attach is unsupported)
    st.divider()
    st.caption("📄 Upload a PDF to Analyze")
    sidebar_pdf = st.file_uploader(
        "Attach a research paper PDF",
        type=["pdf"],
        key="sidebar_pdf_upload",
        help="Upload a local PDF. Its text will be sent to the agent automatically.",
    )
    if sidebar_pdf is not None:
        if st.session_state.get("_sidebar_pdf_name") != sidebar_pdf.name:
            with st.spinner(f"Extracting text from {sidebar_pdf.name}…"):
                extracted = _extract_uploaded_pdf_text(sidebar_pdf)
            if extracted.startswith("[PDF extraction failed"):
                st.error(extracted)
                st.session_state.pop("_sidebar_pdf_text", None)
                st.session_state.pop("_sidebar_pdf_name", None)
            else:
                st.session_state["_sidebar_pdf_text"] = extracted
                st.session_state["_sidebar_pdf_name"] = sidebar_pdf.name
                st.success(f"✅ Ready: **{sidebar_pdf.name}** ({len(extracted):,} chars extracted)")
        else:
            st.success(f"✅ Loaded: **{sidebar_pdf.name}**")
        st.caption("💬 Now type your question in the chat (e.g. 'Analyze this PDF' or 'Summarize the methodology').")
    else:
        # Clear stale sidebar PDF when uploader is cleared
        st.session_state.pop("_sidebar_pdf_text", None)
        st.session_state.pop("_sidebar_pdf_name", None)

    # ── Export chat
    if st.session_state.messages:
        export_md = "\n\n---\n\n".join(
            f"**{'You' if m['role'] == 'user' else 'Assistant'}:**\n\n{m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            label="⬇️ Export Chat (.md)",
            data=export_md,
            file_name="research_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.divider()

    # ── Settings
    with st.expander("⚙️ Settings", expanded=False):
        user_api_key = st.text_input(
            "API Key(s) — Gemini or OpenRouter",
            type="password",
            placeholder="AIza... or sk-or-v1-...",
            help="Optional: enter one or more comma-separated Gemini (AIza...) or OpenRouter (sk-or-v1-...) keys.",
        )
        if user_api_key:
            parsed_keys = _parse_api_keys(user_api_key)
            if parsed_keys:
                if st.session_state.get("_custom_api_keys") != parsed_keys:
                    st.session_state["_custom_api_keys"] = parsed_keys
                    st.session_state["_active_key_idx"] = 0
                    _apply_api_key(parsed_keys[0])
                st.caption(f"✅ {len(parsed_keys)} custom key(s) active")
        else:
            st.session_state.pop("_custom_api_keys", None)
            avail_keys = _get_configured_api_keys()
            if len(avail_keys) > 1:
                st.caption(f"🔑 {len(avail_keys)} fallback keys loaded")

        agent_timeout = st.slider(
            "⏱️ Request timeout (s)",
            min_value=20,
            max_value=180,
            value=int(DEFAULT_TIMEOUT),
            step=10,
            help="Max seconds to wait for the full pipeline to complete.",
        )
        cooldown_secs = st.slider(
            "⏳ Rate-limit cooldown (s)",
            min_value=0,
            max_value=30,
            value=int(DEFAULT_COOLDOWN),
            step=1,
            help="Minimum gap between consecutive API requests.",
        )


# ── Main Chat Interface ───────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🔬 Multi-Agent Research Studio</div>
        <p class="hero-sub">
            Ask anything or search arXiv with a 5-agent AI pipeline
            (Fetcher · Analyzer · Critic · Citation · Summarizer)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Quick-start prompts (shown only when chat is empty) ───────────────────────
selected_quick_prompt = None
if not st.session_state.messages:
    st.caption("✨ **Quick Start — click a prompt or type your own below:**")
    q1, q2, q3 = st.columns(3)
    with q1:
        if st.button("🔍 Multi-agent reasoning papers", use_container_width=True):
            selected_quick_prompt = "Find 2 recent papers on multi-agent reasoning and critique them"
        if st.button("📊 Compare 2 papers on reasoning", use_container_width=True):
            selected_quick_prompt = "Find 2 papers on multi-agent reasoning and generate a paper comparison table"
        if st.button("🌐 Web search: LLM agents", use_container_width=True):
            selected_quick_prompt = "Search the web for recent blog posts and news about LLM agents"
    with q2:
        if st.button("📝 Literature review on RAG", use_container_width=True):
            selected_quick_prompt = "Find 2 recent papers on Retrieval-Augmented Generation (RAG) and write a literature review"
        if st.button("⚡ Transformer efficiency techniques", use_container_width=True):
            selected_quick_prompt = "Research transformer efficiency techniques and score each paper"
        if st.button("🧪 Check reproducibility", use_container_width=True):
            selected_quick_prompt = "Find 1 paper on diffusion models and check if it has a public GitHub repo"
    with q3:
        if st.button("💡 Explain Lenz's law simply", use_container_width=True):
            selected_quick_prompt = "Explain Lenz's law simply with an example"
        if st.button("📋 List my saved notes", use_container_width=True):
            selected_quick_prompt = "List my saved notes"
        if st.button("📄 Export last note to LaTeX", use_container_width=True):
            selected_quick_prompt = "Export my most recent saved note to LaTeX format for Overleaf"

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    avatar = "🧑‍🔬" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ── Chat input (Claude-style inline PDF attachment) ───────────────────────────
chat_submission = st.chat_input(
    "Ask a question, request arXiv research, or attach a PDF…",
    accept_file=True,
    file_type=["pdf"],
)

uploaded_pdf = None
uploaded_pdf_text = None
prompt = selected_quick_prompt

if chat_submission:
    attached_files = getattr(chat_submission, "files", None) or []
    typed_text = (getattr(chat_submission, "text", "") or "").strip()

    if attached_files:
        uploaded_pdf = attached_files[0]
        with st.spinner(f"Reading {uploaded_pdf.name}…"):
            extracted = _extract_uploaded_pdf_text(uploaded_pdf)
        if extracted and not extracted.startswith("[PDF"):
            uploaded_pdf_text = extracted
        else:
            st.error(extracted or "Could not extract text from the attached PDF.")
            uploaded_pdf = None

    if typed_text:
        prompt = typed_text
    elif uploaded_pdf_text:
        prompt = "Analyze and summarize this uploaded paper."

# ── Merge sidebar PDF if no chat-attached PDF was provided ───────────────────
sidebar_pdf_text = st.session_state.get("_sidebar_pdf_text")
sidebar_pdf_name = st.session_state.get("_sidebar_pdf_name")
if sidebar_pdf_text and not uploaded_pdf_text:
    uploaded_pdf_text = sidebar_pdf_text
    # Create a lightweight stub so display_prompt shows the filename
    class _PdfStub:
        name = sidebar_pdf_name or "uploaded_paper.pdf"
    uploaded_pdf = _PdfStub()
    if not prompt:
        prompt = "Analyze and summarize this uploaded paper."

if prompt:
    # If a PDF was attached, prepend its text to the prompt
    if uploaded_pdf_text and uploaded_pdf is not None:
        agent_input_prefix = f"[Uploaded paper text]:\n{uploaded_pdf_text}\n\n"
        display_prompt = f"📄 **{uploaded_pdf.name}**\n\n{prompt}"
    else:
        agent_input_prefix = ""
        display_prompt = prompt

    st.session_state.messages.append({"role": "user", "content": display_prompt})
    with st.chat_message("user", avatar="🧑‍🔬"):
        st.markdown(display_prompt)

    # Build cache key and mode prefix
    cache = st.session_state.setdefault("response_cache", {})
    pdf_tag = uploaded_pdf.name if uploaded_pdf is not None else ""
    cache_key = f"{response_mode}:{pdf_tag}:{prompt.strip().lower()}"

    mode_prefix = {
        "Fast & Concise":           "[Respond concisely in 3-5 bullet points or a short paragraph] ",
        "Deep Research (arXiv + PDF)": "[Use the full research pipeline: search arXiv, extract PDF full text, analyze, critique, and summarize] ",
        "Literature Review / Survey": "[Survey Mode: Synthesize all papers into a structured, publishable Literature Review / Related Work section with chronological and thematic analysis] ",
        "Paper Comparison Table":     "[Comparison Mode: Output an exhaustive side-by-side Markdown comparison matrix table comparing each paper across Method, Dataset/Setup, Strengths, Limitations, and Overall Score] ",
    }.get(response_mode, "")

    agent_prompt = f"{agent_input_prefix}{mode_prefix}{prompt}"

    # Apply user model override
    base_fallback = (
        OPENROUTER_FALLBACK_MODELS
        if st.session_state.get("_active_provider") == "openrouter"
        else FALLBACK_MODELS
    )
    effective_fallback = base_fallback
    if selected_model_override != "Auto (fallback chain)":
        effective_fallback = [selected_model_override] + [
            m for m in base_fallback if m != selected_model_override
        ]

    with st.chat_message("assistant", avatar="🤖"):
        if cache_key in cache:
            # Serve from session cache
            reply = cache[cache_key]
            st.markdown(reply)
            st.caption("⚡ Served from session cache (0 API calls)")
        else:
            # Rate-limit cooldown
            last_req = st.session_state.get("_last_request_time", 0.0)
            elapsed = time.time() - last_req
            if elapsed < cooldown_secs:
                wait_for = cooldown_secs - elapsed
                st.caption(f"⏳ Rate-limit cooldown: waiting {wait_for:.1f}s…")
                time.sleep(wait_for)

            # Pipeline status tracker + reply placeholder
            pipeline_status = st.empty()
            pipeline_status.caption("🧠 Orchestrator is planning the pipeline…")
            reply_placeholder = st.empty()

            try:
                reply = run_agent(
                    agent_prompt,
                    reply_placeholder,
                    pipeline_status,
                    timeout=float(agent_timeout),
                    models=effective_fallback,
                )
                st.session_state["_last_request_time"] = time.time()
                if reply:
                    cache[cache_key] = reply
            except Exception as e:
                err_text = str(e)
                pipeline_status.empty()
                if "401" in err_text or "UNAUTHENTICATED" in err_text or "ACCOUNT_STATE_INVALID" in err_text or "API_KEY_INVALID" in err_text:
                    reply = (
                        "🔑 **Invalid or Disabled Gemini API Key (401):** The API key's bound "
                        "Google Cloud service account is deleted or disabled. "
                        "Create a new key in Google AI Studio and update `GEMINI_API_KEY` in "
                        "Streamlit Cloud → **Manage app → Settings → Secrets**, or paste it in "
                        "the sidebar → **⚙️ Settings**."
                    )
                elif "429" in err_text or "RESOURCE_EXHAUSTED" in err_text:
                    reply = (
                        "⚠️ **Rate limit reached (429):** All fallback models are currently "
                        "rate-limited. Please wait a minute or enter your own Gemini API key "
                        "in the sidebar → ⚙️ Settings."
                    )
                elif "TimeoutError" in err_text or "wait_for" in err_text:
                    reply = (
                        f"⏱️ **Timeout:** The pipeline took longer than {agent_timeout}s. "
                        "Try increasing the timeout in ⚙️ Settings or use Fast & Concise mode."
                    )
                else:
                    reply = f"⚠️ **Agent Error:** `{type(e).__name__}: {e}`"
                reply_placeholder.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
