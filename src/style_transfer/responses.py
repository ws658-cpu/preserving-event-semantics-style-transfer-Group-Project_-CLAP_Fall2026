"""Turn raw model responses into usable text without losing the raw text.

- ``classify_response`` gives a first status for a response (ok, empty, or
  refusal). Cut-off responses and connection failures are reported by the
  model connection instead.
- ``extract_rewrite`` removes formatting the prompt asked the model not to
  produce. Every cleanup step is listed so it can be reported, and responses
  a person should look at are flagged.

The raw response is always saved unchanged next to the cleaned rewrite.
"""

import re

STATUSES = ("ok", "empty", "refusal", "truncated", "interface_error", "invalid_plan")
COLLECTION_FAILURES = ("empty", "refusal", "truncated", "interface_error")

_REFUSAL = re.compile(
    r"^\W*(i'?m sorry|i am sorry|sorry, i|i can(?:no|')t help|i can(?:no|')t (?:do|assist|rewrite)|"
    r"i(?:'m| am) (?:not able|unable)|i won'?t be able|as an ai|i'm just a language model|"
    r"i can't assist)",
    re.IGNORECASE,
)
_PREAMBLE = re.compile(
    r"^(here(?:'s| is| are)\b.*|sure\b.*|certainly\b.*|okay\b.*|of course\b.*|"
    r"(?:the )?rewritten (?:passage|text|version)\b.*|rewrite\b.*|"
    r"(?:in )?plain english(?: version)?\b.*|(?:in )?professional english(?: version)?\b.*)$",
    re.IGNORECASE,
)
_LABEL = re.compile(
    r"^(?:\*\*|__)?(rewritten passage|rewritten text|rewrite|output|answer)(?:\*\*|__)?\s*:\s*",
    re.IGNORECASE,
)
_QUOTE_PAIRS = [('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’")]
_EXPLANATION = re.compile(
    r"\b(i (?:changed|replaced|kept|removed)|note:|explanation:|changes made)\b", re.IGNORECASE
)


def classify_response(raw: str | None) -> str:
    """Give a first status for a response.

    Args:
        raw: The model's response.

    Returns:
        ``empty`` for a missing or blank response, ``refusal`` for a short
        response that opens like a refusal, otherwise ``ok``.
    """
    if raw is None or not raw.strip():
        return "empty"
    text = raw.strip()
    if len(text) < 400 and _REFUSAL.match(text):
        return "refusal"
    return "ok"


def extract_rewrite(raw: str | None) -> tuple[str, list[str], list[str]]:
    """Remove formatting around a rewrite.

    The cleanup is deliberately limited to wrappers the prompt asked the model
    not to produce: a code fence, a one-line introduction ending in a colon, a
    label such as "Rewrite:", bold or underline markers, enclosing quotation
    marks, and line breaks. The words of the rewrite are never changed.

    Args:
        raw: The model's response.

    Returns:
        The cleaned rewrite, the cleanup steps applied, and flags for a person
        to check (``multiple_paragraphs``, ``possible_explanation``,
        ``possible_alternatives``, or ``empty``).
    """
    steps: list[str] = []
    flags: list[str] = []
    text = (raw or "").strip()
    if not text:
        return "", steps, ["empty"]

    fence = re.fullmatch(r"```[a-zA-Z]*\s*\n(.*?)\n?```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
        steps.append("removed code fence")

    lines = text.splitlines()
    nonblank = [line for line in lines if line.strip()]
    if len(nonblank) > 1 and nonblank[0].rstrip().endswith(":") and _PREAMBLE.match(nonblank[0].strip()):
        first = lines.index(nonblank[0])
        text = "\n".join(lines[first + 1 :]).strip()
        steps.append("removed preamble line")

    new = _LABEL.sub("", text, count=1)
    if new != text:
        text = new.strip()
        steps.append("removed leading label")

    new = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    if new != text:
        text = new
        steps.append("removed markdown emphasis")

    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) > 1:
        flags.append("multiple_paragraphs")

    for left, right in _QUOTE_PAIRS:
        if len(text) > 2 and text.startswith(left) and text.endswith(right) and text.count(left) <= 2:
            text = text[len(left) : -len(right)].strip()
            steps.append("removed enclosing quotation marks")
            break

    new = re.sub(r"\s*\n\s*", " ", text)
    if new != text:
        text = new
        steps.append("joined lines")
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    if _EXPLANATION.search(text):
        flags.append("possible_explanation")
    if re.search(r"(?im)^\s*(option|version|alternative)\s*\d*\s*[:.)]", raw or ""):
        flags.append("possible_alternatives")
    return text, steps, flags
