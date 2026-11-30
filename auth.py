"""
Authentication & Login Portal for Multi-Agent Research Studio.
Uses SQLite + scrypt password hashing (Python standard library, zero extra deps).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import re
import secrets
import sqlite3
from pathlib import Path

import streamlit as st

DB_PATH = Path(__file__).resolve().parent / "users.db"

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@contextmanager
def _get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create the users table if it does not already exist."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def _hash_password(password: str, salt: bytes | None = None) -> str:
    if salt is None:
        salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"{salt.hex()}:{derived.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, hash_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False

    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return hmac.compare_digest(derived, expected)


def register_user(username: str, email: str, password: str) -> tuple[bool, str]:
    """Validate inputs and create a new user account."""
    username = username.strip()
    email = email.strip().lower()

    if not _USERNAME_RE.match(username):
        return (
            False,
            "Username must be 3–32 characters using letters, numbers, `.`, `_`, or `-`.",
        )
    if not _EMAIL_RE.match(email):
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    password_hash = _hash_password(password)
    try:
        with _get_connection() as conn:
            conn.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                (username, email, password_hash),
            )
            conn.commit()
        return True, "Account created! You can now sign in."
    except sqlite3.IntegrityError:
        return False, "Username or email is already registered."


def authenticate_user(identifier: str, password: str) -> tuple[bool, dict | None, str]:
    """Authenticate a user by username or email and password."""
    identifier = identifier.strip()
    if not identifier or not password:
        return False, None, "Please enter both your username/email and password."

    with _get_connection() as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash, created_at FROM users "
            "WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE",
            (identifier, identifier),
        ).fetchone()

    if row is None or not _verify_password(password, row["password_hash"]):
        return False, None, "Invalid username/email or password."

    user = {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
    }
    return True, user, "Signed in successfully."


def logout_user() -> None:
    """Clear authentication and user-scoped session state."""
    for key in (
        "auth_user",
        "messages",
        "chat_history",
        "session_id",
        "session_service",
        "runners",
        "response_cache",
        "preview_note",
    ):
        st.session_state.pop(key, None)


def render_login_portal() -> None:
    """Render the centered Sign In / Create Account portal."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #F8FAFC;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0B0F19 !important;
            background-image:
                radial-gradient(circle at 20% 5%, rgba(99, 102, 241, 0.16) 0%, transparent 45%),
                radial-gradient(circle at 80% 15%, rgba(56, 189, 248, 0.10) 0%, transparent 40%) !important;
        }
        .login-hero {
            position: relative;
            overflow: hidden;
            background: rgba(22, 27, 42, 0.75);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 18px;
            padding: 1.65rem 1.85rem;
            margin-bottom: 1.25rem;
            text-align: center;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        }
        .login-kicker {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.10);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            margin-bottom: 0.55rem;
        }
        .login-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin: 0 0 0.35rem 0;
            background: linear-gradient(135deg, #F8FAFC 15%, #A5B4FC 55%, #38BDF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .login-sub {
            font-size: 0.92rem;
            color: #94A3B8 !important;
            margin: 0;
        }
        [data-testid="stForm"] {
            background: rgba(22, 27, 42, 0.75) !important;
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            border-radius: 16px !important;
            padding: 1.25rem !important;
        }
        [data-testid="stTextInput"] input {
            background: rgba(15, 23, 42, 0.8) !important;
            border-color: rgba(255, 255, 255, 0.10) !important;
            color: #F8FAFC !important;
            border-radius: 10px !important;
        }
        [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {
            background: linear-gradient(135deg, #6366F1 0%, #38BDF8 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 11px !important;
            font-weight: 600 !important;
            box-shadow: 0 8px 22px rgba(99, 102, 241, 0.35) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([1, 1.4, 1])
    with center_col:
        st.markdown(
            """
            <div class="login-hero">
                <div class="login-kicker">✦ Autonomous Research Workspace</div>
                <div class="login-title">Multi-Agent Research Studio</div>
                <p class="login-sub">Sign in to access your AI research pipeline</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_login, tab_register = st.tabs(["🔐 Sign In", "📝 Create Account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                identifier = st.text_input(
                    "Username or Email",
                    placeholder="researcher or you@example.com",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                )
                submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                )

            if submitted:
                ok, user, msg = authenticate_user(identifier, password)
                if ok and user is not None:
                    st.session_state["auth_user"] = user
                    st.rerun()
                else:
                    st.error(msg)

        with tab_register:
            with st.form("register_form", clear_on_submit=False):
                new_username = st.text_input(
                    "Username",
                    placeholder="3–32 chars (letters, numbers, . _ -)",
                )
                new_email = st.text_input(
                    "Email",
                    placeholder="you@example.com",
                )
                new_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Minimum 6 characters",
                )
                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password",
                )
                reg_submitted = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    use_container_width=True,
                )

            if reg_submitted:
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = register_user(new_username, new_email, new_password)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)
