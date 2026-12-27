"""Tests du contrôle d'accès sans clé de production."""
from streamlit.testing.v1 import AppTest

from ui.auth import key_fingerprint, load_access_key

KEY = "test-secret-" + "x" * 32


def test_local_key_and_environment_precedence(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"PLATFORM_API_KEY={KEY}\n", encoding="utf-8")
    monkeypatch.delenv("PLATFORM_API_KEY", raising=False)
    assert load_access_key(env) == KEY
    monkeypatch.setenv("PLATFORM_API_KEY", "short")
    assert load_access_key(env) is None


def test_login_and_logout(monkeypatch):
    monkeypatch.setenv("PLATFORM_API_KEY", KEY)
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from ui.auth import require_access\n"
        "require_access()\n"
        "st.write('Zone privée')\n"
    ).run()
    assert not app.exception
    assert not app.markdown
    app.text_input[0].set_value("incorrect")
    app.button[0].click().run()
    assert app.error
    app.text_input[0].set_value(KEY)
    app.button[0].click().run()
    assert not app.exception
    assert any("Zone privée" in item.value for item in app.markdown)
    # Une session authentifiée séparée teste la déconnexion sans les anciens
    # widgets du formulaire que le simulateur conserve après st.rerun().
    logged_in = AppTest.from_string(
        "import streamlit as st\n"
        "from ui.auth import require_access\n"
        "require_access()\n"
        "st.write('Zone privée')\n"
    )
    logged_in.session_state["access_fingerprint"] = key_fingerprint(KEY)
    logged_in.run()
    logged_in.sidebar.button[0].click().run()
    assert not logged_in.exception
    assert logged_in.text_input


def test_missing_key_fails_closed(monkeypatch):
    monkeypatch.setenv("PLATFORM_API_KEY", "")
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from ui.auth import require_access\n"
        "require_access()\n"
        "st.write('Zone privée')\n"
    ).run()
    assert app.error
    assert not app.markdown
