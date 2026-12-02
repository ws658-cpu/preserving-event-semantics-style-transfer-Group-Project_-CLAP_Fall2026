"""Tests for the Streamlit web app (fake model; no network or API key needed)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402
from test_tool import PASSAGE, REWRITE, ScriptedModel  # noqa: E402

from style_transfer import backends  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app(monkeypatch):
    """The app with Gemini replaced by a scripted model and a saved key in place."""
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(backends, "GeminiAPIBackend", lambda **kwargs: ScriptedModel())
    return AppTest.from_file(APP, default_timeout=30).run()


def test_app_starts_without_errors(app):
    """The page loads, with the rewrite button disabled until a passage is typed."""
    assert not app.exception
    assert app.button[0].disabled


def test_app_shows_the_rewrite_and_the_plan(app):
    """A passage and a style give the cleaned rewrite, with the plan in the details."""
    app.text_area(key="passage").input(PASSAGE).run()
    app.radio(key="style").set_value("professional").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.success[0].value == REWRITE
    assert any('"events"' in code.value for code in app.code)


def test_app_example_fills_the_passage(app):
    """Choosing an example copies it into the passage box."""
    app.selectbox(key="example").set_value("Negation and a deadline").run()
    assert app.text_area(key="passage").value == PASSAGE


def test_app_explains_a_missing_key(monkeypatch):
    """Without any API key the page says how to add one instead of failing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(backends, "GEMINI_KEY_FILE", Path("/nonexistent/key"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("No Gemini API key" in w.value for w in at.warning)
