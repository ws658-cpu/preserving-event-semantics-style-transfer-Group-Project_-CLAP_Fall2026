"""Check strategy-C plans: is the model's event record usable JSON?

A plan passes when it contains one JSON object with a non-empty ``events``
list (every event having all the requested fields and an action) and a
``relations`` list whose items have ``from``, ``to``, and ``type`` keys.
A plan that fails is not retried: the rewrite falls back to direct rewriting
(the strategy-A prompt), and the failure is counted.

Passing this check does not mean the plan is correct; whether it captures the
passage's meaning is judged by people.
"""

import json
import re
from dataclasses import asdict, dataclass, field

EVENT_KEYS = (
    "id",
    "action",
    "actor",
    "affected_entity",
    "recipient",
    "negation",
    "modality",
    "time",
    "quantity",
    "location",
    "condition",
    "factuality",
    "notes",
)
FACTUALITY_VALUES = (
    "completed",
    "ongoing",
    "habitual",
    "planned",
    "requested",
    "possible",
    "conditional",
    "hypothetical",
    "general",
    "unspecified",
)
RELATION_KEYS = ("from", "to", "type")


@dataclass
class PlanCheck:
    """The result of checking one strategy-C plan.

    Attributes:
        json_text: The JSON object found in the response, unchanged, or ``None``.
        json_location: Where it was found: ``whole_response``, ``code_fence``,
            ``single_object_embedded_in_text``, ``multiple_code_fences``, or ``none``.
        syntax_valid: The JSON could be parsed.
        structure_valid: The plan passed every required check (no errors).
        n_events: Number of events in the plan.
        errors: Problems that make the plan unusable (they trigger the fallback).
        warnings: Oddities that are recorded but do not trigger the fallback.
    """

    json_text: str | None = None
    json_location: str | None = None
    syntax_valid: bool = False
    structure_valid: bool = False
    n_events: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert the result to a dictionary for saving.

        Returns:
            The fields as a dictionary.
        """
        return asdict(self)


def locate_json(raw: str) -> tuple[str | None, str]:
    """Find the JSON object in a model response.

    Formatting around the object is tolerated (a markdown code fence or a
    sentence before or after it); the object itself is never edited.

    Args:
        raw: The model's full response.

    Returns:
        The JSON text (or ``None``) and where it was found.
    """
    text = (raw or "").strip()
    if not text:
        return None, "none"
    if text.startswith("{") and text.endswith("}"):
        return text, "whole_response"
    fences = re.findall(r"```(?:json|JSON)?\s*\n?(.*?)```", text, re.DOTALL)
    fences = [f.strip() for f in fences if f.strip().startswith("{")]
    if len(fences) == 1:
        return fences[0], "code_fence"
    if len(fences) > 1:
        return None, "multiple_code_fences"
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1], "single_object_embedded_in_text"
    return None, "none"


def _check_events(events: list, errors: list[str], warnings: list[str]) -> list:
    """Check every event of a plan.

    Args:
        events: The plan's ``events`` list.
        errors: List that receives errors.
        warnings: List that receives warnings.

    Returns:
        The event IDs, in order.
    """
    ids = []
    for i, event in enumerate(events, 1):
        if not isinstance(event, dict):
            errors.append(f"event {i} is not an object")
            continue
        missing = [k for k in EVENT_KEYS if k not in event]
        if missing:
            errors.append(f"event {i} missing keys: {missing}")
        action = event.get("action")
        if not isinstance(action, str) or not action.strip():
            errors.append(f"event {i} has no action")
        for key in EVENT_KEYS:
            value = event.get(key)
            if value is not None and not isinstance(value, (str, int, float)):
                if isinstance(value, list) and all(isinstance(x, (str, int, float)) for x in value):
                    warnings.append(f"event {i} field {key} is a list")
                else:
                    errors.append(f"event {i} field {key} must be a string, number, or null")
        factuality = event.get("factuality")
        if isinstance(factuality, str) and factuality not in FACTUALITY_VALUES:
            warnings.append(f"event {i} factuality {factuality!r} not in the requested list")
        extra = set(event) - set(EVENT_KEYS)
        if extra:
            warnings.append(f"event {i} extra keys: {sorted(extra)}")
        ids.append(event.get("id"))
    if len(set(map(str, ids))) != len(ids):
        warnings.append("duplicate event ids")
    return ids


def _check_relations(relations: object, ids: list, errors: list[str], warnings: list[str]) -> None:
    """Check the ``relations`` part of a plan.

    Args:
        relations: The plan's ``relations`` value.
        ids: The event IDs of the plan.
        errors: List that receives errors.
        warnings: List that receives warnings.
    """
    if relations is None:
        errors.append('"relations" key missing (use [] when there are none)')
    elif not isinstance(relations, list):
        errors.append('"relations" must be a list')
    else:
        for j, relation in enumerate(relations, 1):
            if not isinstance(relation, dict) or any(k not in relation for k in RELATION_KEYS):
                errors.append(f"relation {j} must be an object with keys {list(RELATION_KEYS)}")
            elif relation.get("from") not in ids or relation.get("to") not in ids:
                warnings.append(f"relation {j} refers to an unknown event id")


def validate_plan(raw: str) -> PlanCheck:
    """Check the syntax and required structure of a strategy-C plan.

    Args:
        raw: The model's full plan response.

    Returns:
        The check result. ``structure_valid`` is ``True`` only when there are no errors.
    """
    check = PlanCheck()
    json_text, location = locate_json(raw)
    check.json_location = location
    if json_text is None:
        check.errors.append(f"no JSON object found ({location})")
        return check
    check.json_text = json_text
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        check.errors.append(f"JSON syntax error: {exc.msg} at line {exc.lineno} column {exc.colno}")
        return check
    check.syntax_valid = True

    if not isinstance(data, dict):
        check.errors.append("top level must be a JSON object")
        return check
    events = data.get("events")
    if not isinstance(events, list) or not events:
        check.errors.append('"events" must be a non-empty list')
        return check
    ids = _check_events(events, check.errors, check.warnings)
    _check_relations(data.get("relations"), ids, check.errors, check.warnings)
    extra_top = set(data) - {"events", "relations"}
    if extra_top:
        check.warnings.append(f"extra top-level keys: {sorted(extra_top)}")
    if location != "whole_response":
        check.warnings.append(f"JSON located in {location}; surrounding text not used")

    check.n_events = len(events)
    check.structure_valid = not check.errors
    return check
