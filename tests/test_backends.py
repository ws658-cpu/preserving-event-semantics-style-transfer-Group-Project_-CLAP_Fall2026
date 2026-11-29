"""Tests for the Gemini API connection, with a fake API client (no network)."""

import pytest
from google.genai import errors

from style_transfer import backends
from style_transfer.backends import GeminiAPIBackend
from style_transfer.collection import CollectionRun, PauseCollection, run_with_backend
from style_transfer.data import load_sources


class FakeInteraction:
    """Looks like the Gemini API's answer object."""

    def __init__(self, text, status="completed"):
        """Store the answer text and API status."""
        self.output_text, self.status = text, status
        self.id, self.model, self.created = "interaction-1", "gemini-4-hydrogen", "2026-11-22"
        self.usage, self.errors = None, []


class FakeClient:
    """Looks like the Gemini API client; plays back a script of answers or errors."""

    def __init__(self, script):
        """Store the script and record every request."""
        self.script = list(script)
        self.interactions = self
        self.calls = []

    def create(self, **request):
        """Return (or raise) the next scripted item."""
        self.calls.append(request)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def gemini(script, retries=1):
    """A Gemini connection that talks to a fake client without pauses."""
    return GeminiAPIBackend(client=FakeClient(script), min_interval_s=0, max_http_retries=retries)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Skip the waiting between retries."""
    monkeypatch.setattr(backends.time, "sleep", lambda seconds: None)


def test_gemini_sends_fixed_settings_and_reports_details():
    """Gemini sends fixed settings and reports details."""
    backend = gemini([FakeInteraction("Ana did not call.")])
    result = backend("PROMPT")
    assert result["text"] == "Ana did not call." and result["status"] is None
    assert result["extra"]["model_reported"] == "gemini-4-hydrogen"
    assert result["extra"]["api_status"] == "completed" and result["extra"]["http_retries"] == []
    request = backend.client.calls[0]
    assert request["input"] == "PROMPT" and request["store"] is False
    assert request["generation_config"] == {"thinking_level": "low", "max_output_tokens": 2048, "seed": 5400}
    assert "tools" not in request and "temperature" not in request["generation_config"]


@pytest.mark.parametrize(
    "api_status, status",
    [("incomplete", "truncated"), ("failed", "interface_error"), ("cancelled", "interface_error")],
)
def test_gemini_api_statuses_are_translated(api_status, status):
    """Gemini API statuses are translated."""
    assert gemini([FakeInteraction("cut", api_status)])("PROMPT")["status"] == status


def test_gemini_server_error_is_waited_out_and_recorded():
    """Gemini server error is waited out and recorded."""
    server_error = errors.APIError(503, {"error": {"message": "overloaded"}})
    result = gemini([server_error, FakeInteraction("Ana did not call.")])("PROMPT")
    assert result["text"] == "Ana did not call."
    assert result["extra"]["http_retries"][0]["http_status"] == 503


def test_gemini_quota_pauses_the_run_without_recording(data_paths, tmp_path):
    """Gemini quota pauses the run without recording."""
    quota = errors.APIError(429, {"error": {"message": "quota"}})
    backend = gemini([quota, quota])
    with pytest.raises(PauseCollection):
        backend("PROMPT")
    run = CollectionRun("fake", "pilot", load_sources(data_paths.sources), runs_dir=tmp_path)
    run.start_session("fake", backend="gemini_api")
    run_with_backend(run, gemini([quota, quota]), "gemini_api")
    assert run.attempts == []


def test_gemini_other_errors_become_interface_errors(data_paths, tmp_path):
    """Gemini other errors become interface errors."""
    bad_request = errors.APIError(400, {"error": {"message": "bad request"}})
    run = CollectionRun("fake", "pilot", load_sources(data_paths.sources), runs_dir=tmp_path)
    run.start_session("fake", backend="gemini_api")
    run_with_backend(run, gemini([bad_request]), "gemini_api", max_requests=1)
    assert run.attempts[0]["status"] == "interface_error" and "bad request" in run.attempts[0]["note"]


def test_gemini_without_a_key_explains_what_to_do(monkeypatch, tmp_path):
    """Gemini without a key explains what to do."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(backends, "GEMINI_KEY_FILE", tmp_path / "no_key")
    with pytest.raises(RuntimeError, match="no Gemini API key"):
        GeminiAPIBackend()


def test_gemini_key_is_read_from_the_environment_first(monkeypatch, tmp_path):
    """Gemini key is read from the environment first."""
    key_file = tmp_path / "key"
    key_file.write_text("from-file\n", encoding="utf-8")
    monkeypatch.setattr(backends, "GEMINI_KEY_FILE", key_file)
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert backends.read_gemini_key() == "from-env"
    monkeypatch.delenv("GEMINI_API_KEY")
    assert backends.read_gemini_key() == "from-file"


def test_gemini_settings_describe_the_requests():
    """Gemini settings describe the requests."""
    settings = gemini([]).settings()
    assert settings["model_requested"] == "gemini-4-hydrogen" and settings["store"] is False
    assert settings["sdk"].startswith("google-genai")
    assert gemini([]).model_label == "gemini-4-hydrogen (Gemini API)"
