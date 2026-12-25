"""Contrôle d'accès local par clé partagée, vérifié côté serveur."""
import hashlib
import hmac
import os
from pathlib import Path

import streamlit as st

from monprojet.config import PROJECT_ROOT


def load_access_key(env_file: Path = PROJECT_ROOT / ".env") -> str | None:
    """L'environnement a priorité sur le fichier local PLATFORM_API_KEY."""
    value = os.environ.get("PLATFORM_API_KEY")
    if value is None and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, separator, candidate = line.partition("=")
            if separator and name.strip() == "PLATFORM_API_KEY":
                value = candidate.strip().strip("\"'")
                break
    if not value or len(value.encode("utf-8")) < 32:
        return None
    return value


def key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def require_access() -> None:
    """Bloque toute utilisation si la clé est absente ou incorrecte."""
    key = load_access_key()
    if key is None:
        st.error("Accès désactivé. Configurez PLATFORM_API_KEY dans le serveur ou .env.")
        st.stop()
    fingerprint = key_fingerprint(key)
    authenticated = st.session_state.get("access_fingerprint", "")
    if authenticated and hmac.compare_digest(authenticated, fingerprint):
        if st.sidebar.button("Déconnexion"):
            st.session_state.pop("access_fingerprint", None)
            st.session_state.pop("vehicle_result", None)
            st.rerun()
        return
    st.title("Accès à Vehicle Counting")
    with st.form("access_form", clear_on_submit=True):
        supplied = st.text_input("Clé d’accès", type="password")
        submitted = st.form_submit_button("Se connecter")
    if submitted:
        if hmac.compare_digest(supplied.encode("utf-8"), key.encode("utf-8")):
            st.session_state["access_fingerprint"] = fingerprint
            st.rerun()
        st.error("Clé d’accès incorrecte.")
    st.stop()
