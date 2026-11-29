"""Tests for the collection engine: task lists, retries, fallbacks, resuming, and outputs."""

import csv
import json
import shutil

import pytest

from style_transfer.collection import (
    CollectionRun,
    PauseCollection,
    build_tasks,
    run_with_backend,
)
from style_transfer.data import load_sources
from style_transfer.plans import EVENT_KEYS
from style_transfer.prompts import CONFIG_PATH, TEMPLATES_DIR, PromptSet, freeze_version


class FakeModel:
    """Stands in for a language model: valid plans and simple rewrites, with optional failures."""

    def __init__(self, invalid_plans=False, fail_first=0):
        """Set which failures to produce.

        Args:
            invalid_plans: Answer every C plan prompt with broken JSON.
            fail_first: Raise an error for this many first calls.
        """
        self.invalid_plans = invalid_plans
        self.fail_first = fail_first
        self.calls = 0

    def __call__(self, prompt):
        """Answer one prompt."""
        self.calls += 1
        if self.calls <= self.fail_first:
            raise ConnectionError("connection reset by peer")
        passage = prompt.rsplit("Passage:\n", 1)[-1].split("\n\n")[0].strip()
        if prompt.startswith("Extract a structured event record"):
            if self.invalid_plans:
                return '{"events": [{"id": "e1"'
            event = dict.fromkeys(EVENT_KEYS) | {"id": "e1", "action": "write", "factuality": "completed"}
            return json.dumps({"events": [event], "relations": []})
        if prompt.startswith("List the essential facts"):
            return f"The passage states: {passage}"
        return f"Here is the rewrite:\n\n{passage}"


@pytest.fixture
def sources(data_paths):
    """The 80 synthetic passages."""
    return load_sources(data_paths.sources)


@pytest.fixture
def pilot(sources, tmp_path):
    """A pilot run on the synthetic data with an active session."""
    run = CollectionRun("fake", "pilot", sources, runs_dir=tmp_path / "runs")
    run.start_session("fake-model", backend="fake")
    return run


def read_outputs(run):
    """Read a run's outputs.csv."""
    with open(run.dir / "outputs.csv", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


@pytest.mark.parametrize(
    "phase, n_tasks, n_prompts", [("pilot", 6, 10), ("dev", 120, 200), ("test", 360, 600)]
)
def test_task_list_sizes(sources, phase, n_tasks, n_prompts):
    """Task list sizes."""
    tasks = build_tasks("m", phase, sources, 5400, "C38")
    assert len(tasks) == n_tasks
    assert sum(1 if t.strategy == "A" else 2 for t in tasks) == n_prompts
    assert len({t.task_id for t in tasks}) == n_tasks


def test_task_order_is_shuffled_but_reproducible(sources):
    """Task order is shuffled but reproducible."""
    first = [t.task_id for t in build_tasks("m", "dev", sources, 5400, "C38")]
    assert first == [t.task_id for t in build_tasks("m", "dev", sources, 5400, "C38")]
    assert first != [t.task_id for t in build_tasks("m", "dev", sources, 1, "C38")]
    assert first[:3] != sorted(first)[:3]


def test_pilot_passage_must_come_from_the_development_set(sources):
    """Pilot passage must come from the development set."""
    with pytest.raises(ValueError, match="development source"):
        build_tasks("m", "pilot", sources, 5400, "C60")
    with pytest.raises(ValueError, match="phase must be one of"):
        build_tasks("m", "final", sources, 5400, "C38")


def test_new_run_lists_every_task_as_not_collected(pilot):
    """New run lists every task as not collected."""
    rows = read_outputs(pilot)
    assert len(rows) == 6 and {r["collection_status"] for r in rows} == {"not_collected"}
    assert (pilot.dir / "run_manifest.json").exists()


def test_complete_pilot_run(pilot):
    """Complete pilot run."""
    summary = run_with_backend(pilot, FakeModel(), "fake")
    assert summary["complete"] == 6 and summary["submissions_recorded"] == 10
    rows = read_outputs(pilot)
    assert all(r["collection_status"] == "complete" for r in rows)
    assert all(r["extracted_rewrite"] == r["original_text"] for r in rows)
    assert all(r["extraction_steps"] == "removed preamble line" for r in rows)
    c_rows = [r for r in rows if r["strategy"] == "C"]
    assert all(r["plan_json_structure_valid"] == "True" and r["fallback_used"] == "False" for r in c_rows)
    a_rows = [r for r in rows if r["strategy"] == "A"]
    assert all(r["planning_prompt"] == "NA (no plan stage)" for r in a_rows)


def test_rewrite_prompt_contains_the_models_own_plan(pilot):
    """Rewrite prompt contains the models own plan."""
    run_with_backend(pilot, FakeModel(), "fake")
    for row in read_outputs(pilot):
        if row["strategy"] in ("B", "C"):
            assert row["rewriting_prompt"].rstrip().endswith(row["plan_text_used"].strip())


def test_invalid_plan_falls_back_to_direct_rewriting_without_retry(pilot):
    """Invalid plan falls back to direct rewriting without retry."""
    run_with_backend(pilot, FakeModel(invalid_plans=True), "fake")
    rows = [r for r in read_outputs(pilot) if r["strategy"] == "C"]
    assert all(r["fallback_used"] == "True" and r["plan_status"] == "invalid_plan" for r in rows)
    assert all("Event record" not in r["rewriting_prompt"] for r in rows)
    assert pilot.summary()["c_plan_failures"] == 2
    assert len(pilot.attempts) == 10


def test_connection_error_is_recorded_and_retried(pilot):
    """Connection error is recorded and retried."""
    run_with_backend(pilot, FakeModel(fail_first=1), "fake")
    first = pilot.attempts[0]
    assert first["status"] == "interface_error" and "connection reset" in first["note"]
    assert pilot.attempts[1]["prompt_id"] == first["prompt_id"].replace("|a1", "|a2")
    assert pilot.summary()["complete"] == 6 and len(pilot.attempts) == 11


def test_two_failed_attempts_mark_the_task_failed(pilot):
    """Two failed attempts mark the task failed."""
    run_with_backend(pilot, lambda prompt: "", "fake", max_requests=2)
    summary = pilot.summary()
    assert summary["failed"] == 1
    assert (
        "2 failed attempts (empty, empty)"
        in [r for r in read_outputs(pilot) if r["failure_reason"]][0]["failure_reason"]
    )


def test_status_reported_by_the_connection_is_kept(pilot):
    """Status reported by the connection is kept."""
    run_with_backend(
        pilot, lambda prompt: {"text": "Ana", "status": "truncated", "extra": {"n": 1}}, "fake", 1
    )
    assert pilot.attempts[0]["status"] == "truncated" and pilot.attempts[0]["status_source"] == "collector"
    assert pilot.attempts[0]["extra"] == {"n": 1}


def test_pause_stops_without_recording(pilot):
    """Pause stops without recording."""

    def quota_used_up(prompt):
        """Quota used up."""
        raise PauseCollection("daily quota used up")

    run_with_backend(pilot, quota_used_up, "fake")
    assert pilot.attempts == []


def test_stopped_run_resumes_where_it_ended(pilot, sources):
    """Stopped run resumes where it ended."""
    run_with_backend(pilot, FakeModel(), "fake", max_requests=4)
    reopened = CollectionRun("fake", "pilot", sources, runs_dir=pilot.dir.parents[1])
    assert len(reopened.attempts) == 4
    reopened.resume_last_session()
    run_with_backend(reopened, FakeModel(), "fake")
    assert reopened.summary()["complete"] == 6 and len(reopened.attempts) == 10


def test_a_response_cannot_be_saved_twice(pilot):
    """A response cannot be saved twice."""
    request = pilot.next_request()
    pilot.submit(request.prompt_id, "Ana did not call.")
    with pytest.raises(ValueError):
        pilot.submit(request.prompt_id, "Ana did not call.")


def test_submit_needs_a_session_and_a_known_status(sources, tmp_path):
    """Submit needs a session and a known status."""
    run = CollectionRun("fake", "pilot", sources, runs_dir=tmp_path)
    request = run.next_request()
    with pytest.raises(RuntimeError, match="session"):
        run.submit(request.prompt_id, "x")
    run.start_session("fake-model", backend="fake")
    with pytest.raises(ValueError, match="status must be one of"):
        run.submit(request.prompt_id, "x", status="great")
    with pytest.raises(KeyError):
        run.submit("unknown-task|rewrite|a1", "x")
    with pytest.raises(ValueError, match="model name"):
        run.start_session("  ", backend="fake")


def test_test_phase_requires_frozen_unchanged_prompts(sources, tmp_path):
    """Test phase requires frozen unchanged prompts."""
    shutil.copytree(TEMPLATES_DIR / "v1", tmp_path / "vtest")
    prompts = PromptSet("vtest", tmp_path)
    with pytest.raises(RuntimeError, match="not frozen"):
        CollectionRun("fake", "test", sources, tmp_path / "runs", prompts=prompts)
    freeze_version("vtest", "", tmp_path, CONFIG_PATH)
    run = CollectionRun("fake", "test", sources, tmp_path / "runs", prompts=PromptSet("vtest", tmp_path))
    assert len(run.tasks) == 360


def test_prompts_changed_after_collection_started_are_refused(sources, tmp_path):
    """Prompts changed after collection started are refused."""
    shutil.copytree(TEMPLATES_DIR / "v1", tmp_path / "vtest")
    run = CollectionRun("fake", "pilot", sources, tmp_path / "runs", prompts=PromptSet("vtest", tmp_path))
    run.start_session("fake-model", backend="fake")
    run_with_backend(run, FakeModel(), "fake", max_requests=1)
    (tmp_path / "vtest" / "A_rewrite.txt").write_text("changed {{passage}}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after collection started"):
        CollectionRun("fake", "pilot", sources, tmp_path / "runs", prompts=PromptSet("vtest", tmp_path))


def test_run_folder_for_another_task_list_is_refused(pilot, sources):
    """Run folder for another task list is refused."""
    run_with_backend(pilot, FakeModel(), "fake", max_requests=1)
    manifest = pilot.dir / "run_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["task_ids_sha256"] = "something else"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different task list"):
        CollectionRun("fake", "pilot", sources, runs_dir=pilot.dir.parents[1])


def test_attempts_are_saved_with_prompt_and_response_fingerprints(pilot):
    """Attempts are saved with prompt and response fingerprints."""
    run_with_backend(pilot, FakeModel(), "fake", max_requests=1)
    lines = (pilot.dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    assert len(record["prompt_sha256"]) == 64 and len(record["response_sha256"]) == 64
    assert record["session_id"] == pilot.session["session_id"] and record["backend"] == "fake"
