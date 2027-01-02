"""Login and Register views for PaperLoom routed cleanly through `api_client`."""

from __future__ import annotations

import streamlit as st

from frontend import state
from frontend.api_client import api_request, invalidate_data_caches


def render_login_page(backend: str) -> None:
    st.markdown(
        """
    <div style='text-align:center;padding:60px 0 40px'>
        <div style='font-family:monospace;font-size:2.2rem;
                    font-weight:700;letter-spacing:-0.04em;
                    background:linear-gradient(135deg,#6366f1,#a5b4fc);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent'>
            PaperLoom
        </div>
        <div style='color:#8888aa;font-size:0.9rem;margin-top:8px'>
            Local-First PDF Research Intelligence Workspace
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    col = st.columns([1, 2, 1])[1]
    with col:
        tab_login, tab_reg = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            email = st.text_input("Email", placeholder="you@example.com", key="login_email")
            password = st.text_input(
                "Password", type="password", placeholder="••••••••", key="login_pass"
            )
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
            if st.button("Sign In", type="primary", use_container_width=True, key="btn_login"):
                r = api_request(
                    backend,
                    "post",
                    "/auth/login",
                    json={"email": email.strip(), "password": password},
                    include_auth=False,
                    timeout=10.0,
                )
                if r is not None and r.status_code == 200:
                    data = r.json()
                    user_info = data.get("user") if isinstance(data.get("user"), dict) else {}
                    state.set_auth(
                        token=data["access_token"],
                        refresh_token=data.get("refresh_token"),
                        user=str(user_info.get("username") or email.strip()),
                        user_id=str(user_info.get("id") or ""),
                    )
                    invalidate_data_caches()
                    st.rerun()
                elif r is not None:
                    try:
                        detail = r.json().get("detail", "Invalid credentials — please try again.")
                    except ValueError:
                        detail = "Invalid credentials — please try again."
                    st.error(detail)

        with tab_reg:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            r_email = st.text_input("Email", placeholder="you@example.com", key="reg_email")
            r_username = st.text_input("Username", placeholder="researcher_42", key="reg_user")
            r_password = st.text_input(
                "Password", type="password", placeholder="min 10 characters", key="reg_pass"
            )
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
            if st.button("Create Account", type="primary", use_container_width=True, key="btn_reg"):
                r = api_request(
                    backend,
                    "post",
                    "/auth/register",
                    json={
                        "email": r_email.strip(),
                        "username": r_username.strip(),
                        "password": r_password,
                    },
                    include_auth=False,
                    timeout=10.0,
                )
                if r is not None and r.status_code == 201:
                    st.success("✅ Account created — sign in to continue.")
                elif r is not None:
                    try:
                        detail = r.json().get("detail", "Registration failed.")
                    except ValueError:
                        detail = "Registration failed."
                    st.error(detail)
