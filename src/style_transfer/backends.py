"""Connections to the language models.

Every connection is a ``ModelBackend``: calling it with a prompt returns a
dictionary with the response ``text``, an optional ``status`` (``truncated``
or ``interface_error`` when the connection can tell), and ``extra`` details
saved with the attempt. ``settings()`` describes the fixed settings, which are
saved once per session.

- ``GeminiAPIBackend``: Gemini through the official Gemini API.
- ``HFChatBackend``: Qwen, Llama, or any chat model through Hugging Face
  Transformers, run locally or on Google Colab.
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path

from .collection import PauseCollection

logger = logging.getLogger(__name__)

GEMINI_KEY_FILE = Path.home() / ".config" / "style_transfer" / "gemini_api_key"


class ModelBackend(ABC):
    """A connection to one language model.

    Attributes:
        name: Short name of the connection type, saved with every attempt.
    """

    name = "backend"

    @property
    @abstractmethod
    def model_label(self) -> str:
        """The model name to record for the session."""

    @abstractmethod
    def settings(self) -> dict:
        """Describe the fixed settings of this connection.

        Returns:
            Settings to save with the session.
        """

    @abstractmethod
    def __call__(self, prompt: str) -> dict:
        """Send one prompt and return the response.

        Args:
            prompt: The exact prompt.

        Returns:
            ``{"text": ..., "status": ... or None, "extra": {...}}``.
        """


def read_gemini_key() -> str | None:
    """Find the Gemini API key.

    The ``GEMINI_API_KEY`` environment variable is used first, then the file
    ``~/.config/style_transfer/gemini_api_key``. The key is never stored in
    the project folder.

    Returns:
        The key, or ``None`` if none is set.
    """
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key.strip()
    if GEMINI_KEY_FILE.exists():
        return GEMINI_KEY_FILE.read_text(encoding="utf-8").strip() or None
    return None


class GeminiAPIBackend(ModelBackend):
    """Gemini through the official Gemini API (``google-genai``, Interactions API).

    The same settings are sent with every request: the model code, the
    thinking level, the seed, one output limit for every stage (so B and C
    plans have matched limits), no tools, and ``store=False`` (the provider
    does not keep the interaction for later retrieval). Gemini 4 models ignore
    temperature and similar sampling settings, thinking cannot be switched off
    (the lowest level is ``low``), and the seed does not guarantee identical
    outputs.

    Rate-limit and server errors (HTTP 429 and 5xx) are waited out inside the
    connection with growing pauses. If the quota is still exhausted after the
    last try, ``PauseCollection`` stops the run without recording an attempt.
    """

    name = "gemini_api"
    RETRYABLE_HTTP = (429, 500, 502, 503, 504)

    def __init__(
        self,
        model: str = "gemini-4-hydrogen",
        thinking_level: str = "low",
        max_output_tokens: int = 2048,
        seed: int = 5400,
        min_interval_s: float = 2.0,
        max_http_retries: int = 6,
        client: object | None = None,
    ):
        """Set up the connection.

        Args:
            model: The Gemini model code.
            thinking_level: The thinking level.
            max_output_tokens: Output limit for every request (thinking tokens count toward it).
            seed: The seed sent with every request.
            min_interval_s: Minimum pause between requests, in seconds.
            max_http_retries: How often a rate-limit or server error is retried.
            client: An existing API client (used in tests); by default one is
                created with the API key.

        Raises:
            RuntimeError: If no API key is found.
        """
        if client is None:
            from google import genai

            key = read_gemini_key()
            if not key:
                raise RuntimeError(
                    "no Gemini API key found; create one at https://aistudio.google.com/apikey and save it "
                    f"to {GEMINI_KEY_FILE}, or set GEMINI_API_KEY (see docs/RUNNING_MODELS.md)"
                )
            client = genai.Client(api_key=key)
        self.client = client
        self.model, self.thinking_level = model, thinking_level
        self.max_output_tokens, self.seed = max_output_tokens, seed
        self.min_interval_s, self.max_http_retries = min_interval_s, max_http_retries
        self._last_call = 0.0

    @property
    def model_label(self) -> str:
        """The model code and the access route."""
        return f"{self.model} (Gemini API)"

    def settings(self) -> dict:
        """Describe the fixed request settings.

        Returns:
            The API, model, thinking level, output limit, seed, storage, tools,
            and library version.
        """
        try:
            from importlib.metadata import version

            sdk = f"google-genai {version('google-genai')}"
        except Exception:  # noqa: BLE001 - the version is informative only
            sdk = "google-genai (version unknown)"
        return {
            "api": "Gemini API, Interactions API (client.interactions.create)",
            "model_requested": self.model,
            "thinking_level": self.thinking_level,
            "max_output_tokens": self.max_output_tokens,
            "seed": self.seed,
            "store": False,
            "tools": "none",
            "temperature": "not settable (ignored by Gemini 4 models)",
            "sdk": sdk,
        }

    def _wait_for_interval(self) -> None:
        """Keep at least ``min_interval_s`` seconds between requests."""
        wait = self.min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _create(self, prompt: str) -> tuple[object, list[dict]]:
        """Send the request, waiting out rate-limit and server errors.

        Args:
            prompt: The exact prompt.

        Returns:
            The API's interaction object and the list of HTTP errors waited out.

        Raises:
            PauseCollection: If the rate limit or quota is still exceeded after the last try.
            google.genai.errors.APIError: For other API errors (saved as an interface error).
        """
        from google.genai import errors

        http_retries: list[dict] = []
        for attempt in range(self.max_http_retries + 1):
            self._wait_for_interval()
            try:
                interaction = self.client.interactions.create(
                    model=self.model,
                    input=prompt,
                    store=False,
                    generation_config={
                        "thinking_level": self.thinking_level,
                        "max_output_tokens": self.max_output_tokens,
                        "seed": self.seed,
                    },
                )
                return interaction, http_retries
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                message = str(getattr(exc, "message", exc))[:300]
                http_retries.append({"http_status": code, "message": message})
                if code not in self.RETRYABLE_HTTP:
                    raise
                if attempt == self.max_http_retries:
                    if code == 429:
                        raise PauseCollection(
                            f"rate limit or quota still exceeded after {attempt + 1} tries: {message}"
                        ) from exc
                    raise
                pause = min(120, 5 * 2**attempt)
                logger.warning("HTTP %s from the Gemini API; waiting %d s", code, pause)
                time.sleep(pause)
        raise RuntimeError("unreachable")

    def __call__(self, prompt: str) -> dict:
        """Send one prompt to Gemini.

        The API status is translated: ``incomplete`` (stopped at the output
        limit) becomes ``truncated``; ``failed`` or ``cancelled`` becomes
        ``interface_error``. Otherwise the status is left to the collection
        engine (ok, empty, or refusal).

        Args:
            prompt: The exact prompt.

        Returns:
            The response text, the status, and details: interaction ID, the
            model that answered, the API status, token counts, and HTTP retries.
        """
        interaction, http_retries = self._create(prompt)
        usage = getattr(interaction, "usage", None)
        api_status = getattr(interaction, "status", None)
        status = None
        if api_status == "incomplete":
            status = "truncated"
        elif api_status in ("failed", "cancelled"):
            status = "interface_error"
        usage_keys = ("total_input_tokens", "total_output_tokens", "total_thought_tokens", "total_tokens")
        extra = {
            "interaction_id": getattr(interaction, "id", None),
            "model_reported": getattr(interaction, "model", None),
            "api_status": api_status,
            "created": str(getattr(interaction, "created", "")),
            "usage": {k: getattr(usage, k, None) for k in usage_keys} if usage else None,
            "api_errors": [str(e) for e in (getattr(interaction, "errors", None) or [])],
            "http_retries": http_retries,
        }
        return {"text": getattr(interaction, "output_text", None) or "", "status": status, "extra": extra}


class HFChatBackend(ModelBackend):
    """A chat model through Hugging Face Transformers (Qwen, Llama, ...).

    Decoding is greedy (``do_sample=False``): the model always picks its most
    likely next word, so the same hardware and library versions give the same
    output. The same ``max_new_tokens`` is used for every stage, so B and C
    plans have matched limits. A response that uses every allowed token
    without producing an end token is reported as ``truncated`` and retried.
    """

    name = "hf_transformers"

    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        max_new_tokens: int = 1024,
        dtype: str = "auto",
        device_map: str = "auto",
        model: object | None = None,
        tokenizer: object | None = None,
    ):
        """Load the model and its tokenizer.

        Args:
            model_id: The Hugging Face model ID, for example ``Qwen/Qwen2.5-7B-Instruct``.
            revision: The exact model version (commit hash); recommended.
            max_new_tokens: Output limit for every stage.
            dtype: Number format for the weights (``auto`` picks the model's own).
            device_map: Where to place the model (``auto`` uses a GPU when available).
            model: An already loaded model (used in tests).
            tokenizer: An already loaded tokenizer (used in tests).
        """
        self.model_id, self.revision, self.max_new_tokens = model_id, revision, max_new_tokens
        if model is None or tokenizer is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info("loading %s (revision %s)", model_id, revision or "latest")
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, dtype=dtype, device_map=device_map
            )
            model.eval()
        self.model, self.tokenizer = model, tokenizer

    @property
    def model_label(self) -> str:
        """The Hugging Face model ID."""
        return self.model_id

    def settings(self) -> dict:
        """Describe the model version, decoding, and library versions.

        Returns:
            The model ID, the requested and loaded revision, the decoding
            settings, the library versions, and the device.
        """
        import torch
        import transformers

        commit = getattr(getattr(self.model, "config", None), "_commit_hash", None)
        return {
            "model_id": self.model_id,
            "revision_requested": self.revision,
            "revision_loaded": commit,
            "decoding": "greedy (do_sample=False)",
            "max_new_tokens": self.max_new_tokens,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "device": str(getattr(self.model, "device", "unknown")),
        }

    def __call__(self, prompt: str) -> dict:
        """Generate a response to one prompt.

        The prompt is sent as a single user message through the model's chat
        template, with a fresh context every time.

        Args:
            prompt: The exact prompt.

        Returns:
            The response text, ``truncated`` if the output limit was reached
            without an end token, and the token counts.
        """
        import torch

        messages = [{"role": "user", "content": prompt}]
        encoded = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        with torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        n_input = encoded["input_ids"].shape[-1]
        new_tokens = output[0][n_input:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        hit_limit = len(new_tokens) >= self.max_new_tokens and int(new_tokens[-1]) not in eos_ids
        return {
            "text": text,
            "status": "truncated" if hit_limit else None,
            "extra": {
                "input_tokens": int(n_input),
                "new_tokens": int(len(new_tokens)),
                "hit_max_new_tokens": bool(hit_limit),
            },
        }
