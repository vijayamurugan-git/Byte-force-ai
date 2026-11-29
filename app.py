import asyncio
import copy
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# 1. Load GEMINI_API_KEY from local .env OR Streamlit Cloud Secrets BEFORE importing my_agent
load_dotenv(Path(__file__).parent / "my_agent" / ".env")
load_dotenv()
if "GEMINI_API_KEY" in st.secrets:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

# 2. Import your ADK research agent after environment variables are set
from my_agent.agent import root_agent, NOTES_DIR, BIB_FILE, DEADLINES_FILE

st.set_page_config(page_title="Research & Study Agent", page_icon="📚", layout="wide")

APP_NAME = "research_app"
USER_ID = "local_user"
FALLBACK_MODELS = ["gemini-3.8-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]

async def _run_single_model(model_name: str, session_id: str, prompt: str) -> str:
    """Runs the ADK agent with a specific Gemini model."""
    agent_for_model = copy.copy(root_agent)
    agent_for_model.model = model_name
    runner = Runner(
        agent=agent_for_model,
        app_name=APP_NAME,
        session_service=st.session_state.session_service,
    )
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    final_response = ""
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_response = "".join(
                part.text for part in event.content.parts if part.text
            )
    return final_response or "Done! Check your saved notes in the sidebar."


def run_agent(prompt: str, status_box) -> str:
    """Tries models in order with a 45s timeout and clear error reporting."""
    last_error = None
    for model_name in FALLBACK_MODELS:
        status_box.write(f"Querying `{model_name}`...")
        try:
            return asyncio.run(
                asyncio.wait_for(
                    _run_single_model(model_name, st.session_state.session_id, prompt),
                    timeout=45.0,
                )
            )
        except asyncio.TimeoutError:
            last_error = TimeoutError(f"`{model_name}` took longer than 45s to respond.")
            status_box.write(f"`{model_name}` timed out, switching...")
            continue
        except Exception as e:
            last_error = e
            status_box.write(f"`{model_name}` unavailable ({type(e).__name__}), switching...")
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

    # 1. Markdown Study Notes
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

    # 2. BibTeX Citations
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

    # 3. Deadlines
    st.subheader("📅 Deadlines")
    if DEADLINES_FILE.exists() and DEADLINES_FILE.stat().st_size > 0:
        with st.expander("View Logged Deadlines", expanded=True):
            st.markdown(DEADLINES_FILE.read_text(encoding="utf-8"))
    else:
        st.caption("No deadlines logged yet.")


# --- MAIN AREA: Chat Interface ---
st.title("🔬 Academic Research & Study Agent")
st.caption("Powered by Google ADK & Gemini • Searches arXiv, writes Markdown notes, and tracks citations")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box
if prompt := st.chat_input("e.g., Find 2 recent papers on multi-agent reasoning and save their notes"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.status("Running research agent...", expanded=True) as status:
            try:
                reply = run_agent(prompt, status)
                status.update(label="Complete!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Error", state="error", expanded=True)
                reply = f"⚠️ **Agent Error:** `{type(e).__name__}: {e}`"
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()