"""The style transfer tool: a short passage and a target style in, a rewrite out.

The tool uses the same frozen prompts and the same rules as the experiment,
so it behaves like the system that was evaluated:

- B and C first make a plan, then rewrite from the passage and the plan.
- A step that fails technically (empty, refusal, cut off, connection error)
  is tried once more; the content of an answer is never a reason to retry.
- An unusable strategy-C plan falls back to direct rewriting, and the result
  says so.

The user gets only the rewrite; the plan is an internal step. Nothing is
written to the experiment's runs.
"""

import logging
import re
from dataclasses import asdict, dataclass, field

from .backends import ModelBackend
from .plans import validate_plan
from .prompts import STRATEGIES, PromptSet
from .responses import classify_response, extract_rewrite

logger = logging.getLogger(__name__)

DEFAULT_STRATEGY = "C"
MAX_SENTENCES = 2
MAX_WORDS = 60


@dataclass
class RewriteResult:
    """The outcome of one rewrite request.

    Attributes:
        text: The passage that was rewritten.
        style: The target style.
        strategy: The strategy used.
        rewrite: The rewrite, or ``None`` if it failed.
        plan: The model's plan (B and C), or ``None``.
        plan_valid: For C, whether the event record passed the plan check.
        fallback_used: Whether an unusable C plan led to direct rewriting.
        failure: Why no rewrite was produced, if so.
        notes: Messages for the user (scope warnings, fallback, flags).
        steps: Each model call: stage, attempt, and status.
    """

    text: str
    style: str
    strategy: str
    rewrite: str | None = None
    plan: str | None = None
    plan_valid: bool | None = None
    fallback_used: bool = False
    failure: str | None = None
    notes: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether a rewrite was produced."""
        return self.rewrite is not None

    def to_dict(self) -> dict:
        """Convert the result to a dictionary.

        Returns:
            All fields as a dictionary.
        """
        return asdict(self)


def scope_notes(text: str) -> list[str]:
    """Explain when a passage is outside what the tool was evaluated on.

    The tool was designed and evaluated for one or two sentences. Longer
    passages are still rewritten, with a note.

    Args:
        text: The passage.

    Returns:
        Notes for the user; empty when the passage is in scope.
    """
    notes = []
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    if len(sentences) > MAX_SENTENCES:
        notes.append(f"the passage has {len(sentences)} sentences; the tool was evaluated on one or two")
    if len(text.split()) > MAX_WORDS:
        notes.append(f"the passage has more than {MAX_WORDS} words; longer passages were not evaluated")
    return notes


class StyleTransferTool:
    """Rewrite passages in plain or professional English while keeping their meaning.

    Attributes:
        backend: The model connection.
        strategy: The default strategy (``A``, ``B``, or ``C``).
        prompts: The prompt version used.
        max_attempts: Attempts allowed per step (from the experiment's retry rule).
    """

    def __init__(
        self, backend: ModelBackend, strategy: str = DEFAULT_STRATEGY, prompt_version: str | None = None
    ):
        """Set up the tool.

        Args:
            backend: The model connection.
            strategy: The default strategy.
            prompt_version: The prompt version; ``None`` means the active one.

        Raises:
            ValueError: For an unknown strategy.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        self.backend, self.strategy = backend, strategy
        self.prompts = PromptSet(prompt_version)
        self.max_attempts = int(self.prompts.config["retry_rule"]["max_attempts_per_stage"])

    @property
    def styles(self) -> list[str]:
        """The supported target styles."""
        return list(self.prompts.shared["style_names"])

    def _call(self, prompt: str, stage: str, steps: list[dict]) -> str | None:
        """Run one step with the retry rule.

        Args:
            prompt: The prompt.
            stage: ``plan``, ``rewrite``, or ``fallback_rewrite``.
            steps: List that receives a record of every attempt.

        Returns:
            The raw answer, or ``None`` if every attempt failed.
        """
        for attempt in range(1, self.max_attempts + 1):
            note = ""
            try:
                result = self.backend(prompt)
                raw, status = result.get("text", ""), result.get("status")
            except Exception as exc:  # noqa: BLE001 - a failed call is reported, then retried
                raw, status, note = "", "interface_error", repr(exc)[:300]
            status = status or classify_response(raw)
            steps.append({"stage": stage, "attempt": attempt, "status": status, "note": note})
            logger.debug("%s attempt %d: %s", stage, attempt, status)
            if status == "ok":
                return raw
        return None

    def rewrite(self, text: str, style: str, strategy: str | None = None) -> RewriteResult:
        """Rewrite one passage.

        Args:
            text: The passage (one or two sentences).
            style: ``plain`` or ``professional``.
            strategy: ``A``, ``B``, or ``C``; ``None`` means the tool's default.

        Returns:
            The result. ``result.rewrite`` is ``None`` if the model gave no
            usable answer after two tries.

        Raises:
            ValueError: For an empty passage, an unknown style, or an unknown strategy.
        """
        strategy = strategy or self.strategy
        if not text or not text.strip():
            raise ValueError("enter a passage to rewrite")
        if style not in self.styles:
            raise ValueError(f"style must be one of {self.styles}")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        text = text.strip()
        result = RewriteResult(text=text, style=style, strategy=strategy, notes=scope_notes(text))

        stage, plan_text = "rewrite", None
        if strategy in ("B", "C"):
            raw_plan = self._call(self.prompts.render(strategy, "plan", text), "plan", result.steps)
            if raw_plan is None:
                result.failure = "the model gave no usable plan after two tries"
                return result
            if strategy == "C":
                check = validate_plan(raw_plan)
                result.plan_valid = check.structure_valid
                result.plan = check.json_text or raw_plan.strip()
                if check.structure_valid:
                    plan_text = check.json_text
                else:
                    stage, result.fallback_used = "fallback_rewrite", True
                    result.notes.append(
                        "the event record was unusable (" + "; ".join(check.errors[:2]) + "), "
                        "so the passage was rewritten directly"
                    )
            else:
                plan_text = result.plan = raw_plan.strip()

        prompt = self.prompts.render(strategy, stage, text, style, plan_text)
        raw = self._call(prompt, stage, result.steps)
        if raw is None:
            result.failure = "the model gave no usable rewrite after two tries"
            return result
        result.rewrite, _, flags = extract_rewrite(raw)
        if flags:
            result.notes.append("please check the rewrite: " + ", ".join(flags))
        return result
