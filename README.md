# Multi‑Agent Research Studio

A Streamlit application that orchestrates a **5‑agent pipeline** (Fetcher → Analyzer → Critic → Citation → Summarizer) for rapid literature research, PDF analysis, and AI‑generated summaries.

---

## 🚀 Quick Start
```bash
# Clone the repo (if not already)
git clone <repo‑url>
cd <repo‑folder>

# Install dependencies
pip install -r requirements.txt

# Run the app locally
streamlit run app.py
```

> The app will launch with a **glass‑morphic dark‑mode theme** (see below).

---

## 🎨 Dark‑Mode UI Theme (Glassmorphic)
The UI has been fully restyled to a sleek, glass‑morphic dark theme inspired by Perplexity AI, Linear, and Raycast.

### Key Visual Elements
- **Background:** `#0B0F19` (deep slate/obsidian) with subtle radial gradients.
- **Glass Cards:** `rgba(22, 27, 42, 0.75)` with a 1 px `rgba(255,255,255,0.08)` border and backdrop blur.
- **Accent Gradient:** `linear-gradient(135deg, #6366F1 0%, #38BDF8 100%)` used for primary CTA buttons and the hero header.
- **Typography:** Inter & Plus Jakarta Sans fonts loaded via Google Fonts.
- **Hero Header:** Full‑width banner with radial glow and a pill‑style pipeline visualizer.
- **Chat Bubbles:** User messages get a subtle indigo gradient background; assistant messages sit in a dark glass card.
- **Sidebar:** Mini‑cards with glass‑morphic background, hover transitions, and a gradient **“New Research Chat”** CTA button.
- **File Uploader & Inputs:** Dark‑styled, border‑radius 12 px, with focus rings matching the accent gradient.

### Where the Theme Lives
All CSS lives in a single `st.markdown(..., unsafe_allow_html=True)` block near the top of **`app.py`** (around line 190).  If you need to tweak colours or spacing, edit the `:root` variables:
```css
:root {
    --bg-obsidian: #0B0F19;
    --glass-card: rgba(22, 27, 42, 0.75);
    --glass-border: rgba(255, 255, 255, 0.08);
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --accent-gradient: linear-gradient(135deg, #6366F1 0%, #38BDF8 100%);
}
```

### Adding a Light‑Mode Toggle (Optional)
If you later want a user‑controlled theme switch, add a `st.session_state['theme']` flag and render the appropriate CSS block based on its value. See the **Streamlit Theme Toggle** pattern on StackOverflow for a quick implementation.

---

## 📧 Email Digest Configuration
The app can send a daily research digest via email.  The following Streamlit **Secrets** (or `.env` entries) are required:
```dotenv
DIGEST_SMTP_HOST=your.smtp.host
DIGEST_SMTP_PORT=587
DIGEST_FROM_EMAIL=your@email.com
DIGEST_EMAIL_PASSWORD=yourpassword
DIGEST_TO_EMAIL=recipient@email.com
```
These values are loaded at startup (see lines 41‑55 in `app.py`).  Ensure they are present in **`streamlit.secrets.toml`** or a local `.env` file under `my_agent/`.

---

## 🛠️ Development Notes
- **Agent Factory:** `create_root_agent()` now generates fresh sub‑agents on each request to avoid `ValidationError` about duplicate parents.
- **LiteLLM Timeout Fix:** `LITELLM_LOCAL_MODEL_COST_MAP=True` and runner initialization moved before the async timeout.
- **Rate‑Limit Handling:** Automatic rotation of API keys and graceful fall‑backs are built into `run_agent()`.

---

## 📄 License
MIT License © 2026 Vijayamurugan
