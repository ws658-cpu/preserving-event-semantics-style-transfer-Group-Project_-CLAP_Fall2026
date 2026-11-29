"""Tests for checking strategy-C plans."""

import json

import pytest

from style_transfer.plans import EVENT_KEYS, validate_plan


def event(**fields):
    """Build a complete event with every key, overriding some fields."""
    record = dict.fromkeys(EVENT_KEYS)
    record.update(id="e1", action="send", factuality="planned")
    record.update(fields)
    return record


def plan(events=None, relations=None, **extra):
    """Build a plan as JSON text."""
    data = {"events": events if events is not None else [event()], "relations": relations or []}
    data.update(extra)
    return json.dumps(data)


def test_complete_plan_is_valid():
    """Complete plan is valid."""
    check = validate_plan(plan())
    assert check.structure_valid and check.syntax_valid
    assert check.json_location == "whole_response" and check.n_events == 1
    assert check.errors == [] and check.warnings == []


@pytest.mark.parametrize(
    "raw, location",
    [
        ("Here is the record:\n```json\n" + plan() + "\n```", "code_fence"),
        ("Sure. " + plan() + " Hope this helps.", "single_object_embedded_in_text"),
    ],
)
def test_json_around_formatting_is_found_and_noted(raw, location):
    """Json around formatting is found and noted."""
    check = validate_plan(raw)
    assert check.structure_valid and check.json_location == location
    assert check.json_text == plan()
    assert any("surrounding text not used" in w for w in check.warnings)


@pytest.mark.parametrize(
    "raw, message",
    [
        ("", "no JSON object found (none)"),
        ("I cannot do that.", "no JSON object found"),
        ("```json\n{}\n```\n```json\n{}\n```", "multiple_code_fences"),
        ('{"events": [', "no JSON object found"),
        ('{"events": [}', "JSON syntax error"),
        (plan(events=[]), '"events" must be a non-empty list'),
        (plan(events=[event(action=None)]), "has no action"),
        (plan(events=["send"]), "event 1 is not an object"),
        (plan(events=[event(time={"start": "Monday"})]), "field time must be a string, number, or null"),
        (json.dumps({"events": [event()]}), '"relations" key missing'),
        (json.dumps({"events": [event()], "relations": {}}), '"relations" must be a list'),
    ],
)
def test_unusable_plans_are_invalid(raw, message):
    """Unusable plans are invalid."""
    check = validate_plan(raw)
    assert not check.structure_valid
    assert any(message in e for e in check.errors)


def test_missing_event_key_is_an_error():
    """Missing event key is an error."""
    incomplete = event()
    del incomplete["modality"]
    check = validate_plan(plan(events=[incomplete]))
    assert not check.structure_valid and "missing keys: ['modality']" in check.errors[0]


def test_v1_pilot_relation_keys_are_rejected():
    """V1 pilot relation keys are rejected."""
    relation = {"source": "e1", "target": "e2", "type": "request"}
    check = validate_plan(plan(events=[event(), event(id="e2")], relations=[relation]))
    assert not check.structure_valid
    assert check.errors == ["relation 1 must be an object with keys ['from', 'to', 'type']"]


def test_top_level_list_is_invalid():
    """Top level list is invalid."""
    assert validate_plan("[1, 2]").errors == ["no JSON object found (none)"]


@pytest.mark.parametrize(
    "raw, warning",
    [
        (plan(events=[event(time=["Monday", "Friday"])]), "field time is a list"),
        (plan(events=[event(factuality="certain")]), "factuality 'certain' not in the requested list"),
        (plan(events=[event(extra_field="x")]), "extra keys: ['extra_field']"),
        (plan(events=[event(), event()]), "duplicate event ids"),
        (plan(relations=[{"from": "e1", "to": "e9", "type": "cause"}]), "refers to an unknown event id"),
        (plan(summary="x"), "extra top-level keys: ['summary']"),
    ],
)
def test_oddities_are_warnings_not_errors(raw, warning):
    """Oddities are warnings not errors."""
    check = validate_plan(raw)
    assert check.structure_valid
    assert any(warning in w for w in check.warnings)


def test_result_converts_to_a_dictionary_for_saving():
    """Result converts to a dictionary for saving."""
    saved = validate_plan(plan()).to_dict()
    assert saved["structure_valid"] is True and saved["n_events"] == 1
