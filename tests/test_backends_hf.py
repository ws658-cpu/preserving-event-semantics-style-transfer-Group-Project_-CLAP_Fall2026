"""Tests for the Hugging Face connection, with a fake model and tokenizer (no download).

These tests need PyTorch (installed with the ``hf`` extras); without it they are skipped.
"""

import pytest

from style_transfer.backends import HFChatBackend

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
