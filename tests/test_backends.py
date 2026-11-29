"""Tests for the model connections, with fake API clients and fake models (no network)."""

import pytest
from google.genai import errors

from style_transfer import backends
from style_transfer.backends import GeminiAPIBackend, HFChatBackend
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


torch = pytest.importorskip("torch")


class FakeTokenizer:
    """Looks like a Hugging Face tokenizer with a chat template."""

    eos_token_id, pad_token_id = 2, None

    def apply_chat_template(self, messages, **options):
        """Turn the single user message into three input tokens."""
        assert options["return_dict"] and options["add_generation_prompt"]
        assert messages == [{"role": "user", "content": "PROMPT"}]
        return {"input_ids": torch.tensor([[5, 6, 7]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        """Write token numbers as words, dropping the end token."""
        return " ".join(str(int(i)) for i in ids if int(i) != 2)


class FakeModel:
    """Looks like a Hugging Face model that appends a fixed list of new tokens."""

    device = "cpu"

    def __init__(self, new_tokens):
        """Store the tokens to generate."""
        self.new_tokens = new_tokens

    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
        """Return the input followed by the new tokens, checking greedy decoding."""
        assert do_sample is False and pad_token_id == 2
        return torch.cat([input_ids, torch.tensor([self.new_tokens[:max_new_tokens]])], dim=1)


def hf(new_tokens, max_new_tokens=3):
    """A Hugging Face connection with a fake model and tokenizer."""
    return HFChatBackend(
        "fake/model", max_new_tokens=max_new_tokens, model=FakeModel(new_tokens), tokenizer=FakeTokenizer()
    )


def test_hf_answer_that_ends_normally():
    """Hugging Face answer that ends normally."""
    result = hf([9, 9, 2])("PROMPT")
    assert result["text"] == "9 9" and result["status"] is None
    assert result["extra"] == {"input_tokens": 3, "new_tokens": 3, "hit_max_new_tokens": False}


def test_hf_answer_cut_off_at_the_limit_is_truncated():
    """Hugging Face answer cut off at the limit is truncated."""
    result = hf([9, 9, 9, 9])("PROMPT")
    assert result["status"] == "truncated" and result["extra"]["hit_max_new_tokens"]


def test_hf_settings_record_decoding_and_versions():
    """Hugging Face settings record decoding and versions."""
    settings = hf([2]).settings()
    assert settings["decoding"] == "greedy (do_sample=False)" and settings["max_new_tokens"] == 3
    assert settings["model_id"] == "fake/model" and "transformers_version" in settings
    assert hf([2]).model_label == "fake/model"
