import asyncio
import copy
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# 1. Load GEMINI_API_KEY before importing my_agent
load_dotenv(Path(__file__).parent / "my_agent" / ".env")
load_dotenv()
if "GEMINI_API_KEY" in st.secrets:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

from my_agent.agent import root_agent, NOTES_DIR, BIB_FILE, DEADLINES_FILE

st.set_page_config(page_title="Research & Study Agent", page_icon="📚", layout="wide")

APP_NAME = "research_app"
USER_ID = "local_user"
# Put the fast, available model first to avoid 503 retry delays
FALLBACK_MODELS = ["gemini-3.6-flash", "gemini-3.8-flash-lite", "gemini-3.8-flash"]


def get_runner(model_name: str) -> Runner:
    """Caches one ADK Runner per model in session_state so it isn't rebuilt every turn."""
    runners = st.session_state.setdefault("runners", {})
    if model_name not in runners:
        agent_copy = copy.copy(root_agent)
        agent_copy.model = model_name
        runners[model_name] = Runner(
            agent=agent_copy,
            app_name=APP_NAME,
            session_service=st.session_state.session_service,
        )
    return runners[model_name]


async def _stream_single_model(model_name: str, session_id: str, prompt: str, placeholder) -> str:
    """Streams chunks from ADK directly into a Streamlit placeholder for instant visual feedback."""
    runner = get_runner(model_name)
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    accumulated = ""

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        if event.content and event.content.parts:
            chunk = "".join(part.text for part in event.content.parts if part.text)
            if chunk:
                if event.is_final_response():
                    accumulated = chunk
                else:
                    accumulated += chunk
                placeholder.markdown(accumulated + "▌")

    final_text = accumulated or "Done! Check your saved notes in the sidebar."
    placeholder.markdown(final_text)
    return final_text


def run_agent_fast(prompt: str, placeholder) -> str:
    """Runs the cached runner with fast failover and live UI updates."""
    last_error = None
    for model_name in FALLBACK_MODELS:
        try:
            return asyncio.run(
                asyncio.wait_for(
                    _stream_single_model(
                        model_name, st.session_state.session_id, prompt, placeholder
                    ),
                    timeout=35.0,
                )
            )
        except Exception as e:
            last_error = e
            placeholder.caption(f"Switching from `{model_name}`...")
            continue
    raise last_error


# Initialize Session once per browser session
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


# --- SIDEBAR: Saved Notes, BibTeX & Deadlines ---
with st.sidebar:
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


# --- MAIN AREA: Chat Interface ---
st.title("🔬 Academic Research & Study Agent")
st.caption("Powered by Google ADK & Gemini • Searches arXiv, writes Markdown notes, and tracks citations")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("e.g., Find 2 recent papers on multi-agent reasoning and save their notes"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        reply_placeholder = st.empty()
        reply_placeholder.caption("Thinking...")
        try:
            reply = run_agent_fast(prompt, reply_placeholder)
        except Exception as e:
            reply = f"⚠️ **Agent Error:** `{type(e).__name__}: {e}`"
            reply_placeholder.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()