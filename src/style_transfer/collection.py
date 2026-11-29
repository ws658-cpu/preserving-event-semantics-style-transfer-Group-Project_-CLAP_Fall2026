"""Collect model outputs for one model and one phase, safely and reproducibly.

Vocabulary:

- **task**: one requested rewrite, that is one (passage, style, strategy) for
  one model and phase. Example ID: ``gemini_api-dev-C38-plain-B``.
- **stage**: one model call inside a task. A: rewrite. B and C: plan, then
  rewrite (C uses ``fallback_rewrite`` instead when its plan is unusable).
- **attempt**: one prompt sent and the response received. Every attempt is
  appended to ``attempts.jsonl`` and never edited or deleted.

The state of every task is recomputed from ``attempts.jsonl``, so a stopped
run resumes exactly where it ended, and a response cannot be saved twice.
"""

import csv
import json
import logging
import os
import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .data import Source
from .plans import validate_plan
from .prompts import STRATEGIES, STRATEGY_STAGES, STYLES, PromptSet, sha256_text
from .responses import COLLECTION_FAILURES, STATUSES, classify_response, extract_rewrite

logger = logging.getLogger(__name__)

RUNS_DIR = Path("runs")
PHASES = ("pilot", "dev", "test")


class PauseCollection(Exception):
    """Raised by a model connection to stop a run without recording an attempt.

    Used when continuing is pointless for now, for example when a daily quota
    is used up. The run resumes later from where it stopped.
    """


def utc_now() -> str:
    """Give the current time in UTC.

    Returns:
        An ISO 8601 timestamp with seconds, for example ``2026-11-22T22:26:02+00:00``.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Task:
    """One requested rewrite.

    Attributes:
        task_id: ``<model>-<phase>-<source>-<style>-<strategy>``.
        model_key: Short model name used for the run folder.
        phase: ``pilot``, ``dev``, or ``test``.
        source_id: The passage ID.
        split: The passage's split.
        source_family: The passage's family.
        source_type: ``coedit`` or ``original_challenge``.
        text: The passage.
        style: ``plain`` or ``professional``.
        strategy: ``A``, ``B``, or ``C``.
        order: Position in the shuffled task list.
    """

    task_id: str
    model_key: str
    phase: str
    source_id: str
    split: str
    source_family: str
    source_type: str
    text: str
    style: str
    strategy: str
    order: int


@dataclass(frozen=True)
class PromptRequest:
    """The next prompt to send, with everything needed to record its response.

    Attributes:
        prompt_id: ``<task_id>|<stage>|a<attempt number>``.
        task_id: The task this prompt belongs to.
        source_id: The passage ID.
        style: The target style.
        strategy: The strategy.
        stage: ``plan``, ``rewrite``, or ``fallback_rewrite``.
        attempt_no: 1 for the first try, 2 for the retry.
        prompt_text: The exact prompt.
        template_id: The template used, for example ``v2/C_plan.txt``.
        prompt_sha256: Fingerprint of the prompt text.
        plan_attempt_id: For B and C rewrites, the attempt whose plan is inserted.
        is_fallback: Whether this is a fallback rewrite.
    """

    prompt_id: str
    task_id: str
    source_id: str
    style: str
    strategy: str
    stage: str
    attempt_no: int
    prompt_text: str
    template_id: str
    prompt_sha256: str
    plan_attempt_id: str | None
    is_fallback: bool


def build_tasks(
    model_key: str, phase: str, sources: list[Source], seed: int, pilot_source_id: str
) -> list[Task]:
    """List every task of a phase in a reproducible shuffled order.

    The pilot uses one development passage; the dev and test phases use every
    passage of that split. Each passage gets both styles and all three
    strategies. Shuffling spreads strategies and styles over the run, so a
    change in the model's behaviour during the run cannot line up with one
    strategy. The same seed, model, and phase always give the same order.

    Args:
        model_key: Short model name.
        phase: ``pilot``, ``dev``, or ``test``.
        sources: All passages.
        seed: The experiment's random seed.
        pilot_source_id: The passage used in the pilot.

    Returns:
        The tasks, in collection order.

    Raises:
        ValueError: For an unknown phase or a pilot passage outside the development set.
    """
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")
    if phase == "pilot":
        chosen = [s for s in sources if s.source_id == pilot_source_id]
        if not chosen or chosen[0].split != "dev":
            raise ValueError(f"pilot source {pilot_source_id} must be a development source")
    else:
        chosen = [s for s in sources if s.split == phase]
    combos = [(s, style, strategy) for s in chosen for style in STYLES for strategy in STRATEGIES]
    random.Random(f"{seed}-{model_key}-{phase}").shuffle(combos)
    return [
        Task(
            task_id=f"{model_key}-{phase}-{s.source_id}-{style}-{strategy}",
            model_key=model_key,
            phase=phase,
            source_id=s.source_id,
            split=s.split,
            source_family=s.source_family,
            source_type=s.source_type,
            text=s.text,
            style=style,
            strategy=strategy,
            order=i,
        )
        for i, (s, style, strategy) in enumerate(combos)
    ]


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON Lines file.

    Args:
        path: The file; a missing file counts as empty.

    Returns:
        One dictionary per line.
    """
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    """Append one record to a JSON Lines file and force it onto the disk.

    Args:
        path: The file.
        record: The record to add.
    """
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        fp.flush()
        os.fsync(fp.fileno())


class CollectionRun:
    """One model, one phase, and one prompt version, stored in ``runs/<model>/<phase>__<version>/``.

    Files in the run folder:

    - ``attempts.jsonl``: every prompt sent and response received (the record).
    - ``sessions.jsonl``: the model settings of each sitting.
    - ``run_manifest.json``: the task list fingerprint and prompt fingerprints.
    - ``outputs.csv``: one row per task, rebuilt from the attempts.
    - ``attempts.csv``: the attempts as a table.
    """

    OUTPUT_COLUMNS = [
        "output_id",
        "task_id",
        "model_key",
        "phase",
        "sentence_id",
        "split",
        "source_family",
        "source_type",
        "original_text",
        "target_style",
        "strategy",
        "collection_status",
        "failure_reason",
        "model_label_visible",
        "prompt_version",
        "planning_prompt",
        "plan_raw_response",
        "plan_text_used",
        "plan_status",
        "plan_json_syntax_valid",
        "plan_json_structure_valid",
        "plan_json_location",
        "plan_validation_errors",
        "plan_validation_warnings",
        "plan_n_events",
        "plan_word_count",
        "fallback_used",
        "rewriting_prompt",
        "raw_response",
        "extracted_rewrite",
        "extraction_steps",
        "extraction_flags",
        "plan_collected_at_utc",
        "collected_at_utc",
        "rewrite_attempt_no",
        "n_attempts_total",
        "n_failed_attempts",
        "session_ids",
        "backend",
        "notes",
    ]
    ATTEMPT_COLUMNS = [
        "attempt_id",
        "prompt_id",
        "task_id",
        "stage",
        "attempt_no",
        "status",
        "status_source",
        "suggested_status",
        "is_fallback",
        "collected_at_utc",
        "local_date",
        "session_id",
        "model_label_visible",
        "backend",
        "prompt_version",
        "template_id",
        "prompt_sha256",
        "response_sha256",
        "note",
        "prompt_text",
        "raw_response",
    ]

    def __init__(
        self,
        model_key: str,
        phase: str,
        sources: list[Source],
        runs_dir: Path = RUNS_DIR,
        prompt_version: str | None = None,
        prompts: PromptSet | None = None,
    ):
        """Open (or create) the run folder and replay its attempts.

        Args:
            model_key: Short model name, for example ``qwen2.5-7b-instruct``.
            phase: ``pilot``, ``dev``, or ``test``.
            sources: All passages.
            runs_dir: The folder that holds every run.
            prompt_version: The prompt version; ``None`` means the active one.
            prompts: An already loaded prompt set (overrides ``prompt_version``).

        Raises:
            RuntimeError: For the test phase with unfrozen or changed prompts,
                or when the run folder belongs to a different task list or prompts.
        """
        self.prompts = prompts or PromptSet(prompt_version)
        self.config = self.prompts.config
        if phase == "test":
            self.prompts.verify_frozen()
        self.model_key, self.phase, self.version = model_key, phase, self.prompts.version
        self.max_attempts = int(self.config["retry_rule"]["max_attempts_per_stage"])
        self.dir = Path(runs_dir) / model_key / f"{phase}__{self.version}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.attempts_path = self.dir / "attempts.jsonl"
        self.sessions_path = self.dir / "sessions.jsonl"
        self.tasks = build_tasks(
            model_key, phase, sources, self.config["random_seed"], self.config["pilot_source_id"]
        )
        self.task_by_id = {t.task_id: t for t in self.tasks}
        self._write_manifest()
        self.attempts = read_jsonl(self.attempts_path)
        self.sessions = read_jsonl(self.sessions_path)
        self.session: dict | None = None
        self.export_outputs()
        logger.info(
            "opened %s: %d tasks, %d attempts recorded", self.dir, len(self.tasks), len(self.attempts)
        )

    def _write_manifest(self) -> None:
        """Write ``run_manifest.json``, or check it against a run already started.

        For a started run, the task list and the fingerprint of every file that
        determines the prompts must match the manifest. Fingerprints of other
        files that older manifests also list are not compared.

        Raises:
            RuntimeError: If collection started with a different task list or
                different prompt files.
        """
        manifest = {
            "model_key": self.model_key,
            "phase": self.phase,
            "prompt_version": self.version,
            "prompt_frozen": self.prompts.is_frozen(),
            "template_sha256": self.prompts.file_hashes(),
            "n_tasks": len(self.tasks),
            "expected_submissions_without_retries": sum(len(STRATEGY_STAGES[t.strategy]) for t in self.tasks),
            "task_ids_sha256": sha256_text("\n".join(t.task_id for t in self.tasks)),
        }
        path = self.dir / "run_manifest.json"
        started = self.attempts_path.exists() and self.attempts_path.stat().st_size > 0
        if path.exists() and started:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old["task_ids_sha256"] != manifest["task_ids_sha256"]:
                raise RuntimeError(f"{path} was created for a different task list")
            recorded = old["template_sha256"]
            if any(recorded.get(name) != digest for name, digest in manifest["template_sha256"].items()):
                raise RuntimeError(
                    f"prompt files of version {self.version} changed after collection started in {self.dir}; "
                    "save the revision as a new prompt version instead"
                )
            return
        manifest["created_at_utc"] = utc_now()
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def start_session(self, model_label: str, backend: str, **settings: object) -> str:
        """Record the model and its settings before sending prompts.

        Args:
            model_label: The model name as the provider reports it.
            backend: How the model is reached, for example ``gemini_api``.
            **settings: Any other settings to record (decoding, limits, versions).

        Returns:
            The new session ID.

        Raises:
            ValueError: If the model label is empty.
        """
        if not model_label or not model_label.strip():
            raise ValueError("record the model name")
        record = {
            "record_type": "session",
            "session_id": uuid.uuid4().hex[:12],
            "started_at_utc": utc_now(),
            "local_date": datetime.now().strftime("%Y-%m-%d"),
            "model_key": self.model_key,
            "model_label_visible": model_label.strip(),
            "backend": backend,
            **settings,
        }
        append_jsonl(self.sessions_path, record)
        self.sessions.append(record)
        self.session = record
        logger.info("session %s started (%s, %s)", record["session_id"], model_label, backend)
        return record["session_id"]

    def resume_last_session(self) -> dict:
        """Continue with the most recent session's settings.

        Returns:
            The session record.

        Raises:
            RuntimeError: If no session was started yet.
        """
        if not self.sessions:
            raise RuntimeError("no earlier session in this run; start a session first")
        self.session = self.sessions[-1]
        return self.session

    def _attempts_by_task(self) -> dict[str, list[dict]]:
        """Group the recorded attempts by task.

        Returns:
            A mapping from task ID to its attempts, in order.
        """
        grouped: dict[str, list[dict]] = {}
        for attempt in self.attempts:
            grouped.setdefault(attempt["task_id"], []).append(attempt)
        return grouped

    def task_state(self, task: Task, task_attempts: list[dict] | None = None) -> dict:
        """Work out where a task stands by replaying its attempts.

        A stage is finished by its first attempt with status ``ok`` (or
        ``invalid_plan`` for a C plan, which switches the next stage to the
        fallback rewrite). A stage with ``max_attempts`` failed attempts makes
        the task ``failed``.

        Args:
            task: The task.
            task_attempts: Its attempts; read from the run when ``None``.

        Returns:
            A dictionary with ``status`` (``not_started``, ``in_progress``,
            ``complete``, or ``failed``), ``pending`` (the next (stage, attempt
            number) or ``None``), ``used`` (the attempt used for each stage),
            ``plan_valid``, ``fallback``, and ``failure`` (the reason, if failed).
        """
        if task_attempts is None:
            task_attempts = self._attempts_by_task().get(task.task_id, [])
        used: dict[str, dict] = {}
        plan_valid, fallback = None, False
        stages = list(STRATEGY_STAGES[task.strategy])
        i = 0
        while i < len(stages):
            stage = stages[i]
            attempts = [a for a in task_attempts if a["stage"] == stage]
            final = [a for a in attempts if a["status"] in ("ok", "invalid_plan")]
            if final:
                used[stage] = final[0]
                if task.strategy == "C" and stage == "plan":
                    plan_valid = final[0]["status"] == "ok"
                    if not plan_valid:
                        stages[i + 1] = "fallback_rewrite"
                        fallback = True
                i += 1
                continue
            if len(attempts) >= self.max_attempts:
                statuses = ", ".join(a["status"] for a in attempts)
                return {
                    "status": "failed",
                    "pending": None,
                    "used": used,
                    "plan_valid": plan_valid,
                    "fallback": fallback,
                    "failure": f"{stage}: {len(attempts)} failed attempts ({statuses})",
                }
            return {
                "status": "in_progress" if task_attempts else "not_started",
                "pending": (stage, len(attempts) + 1),
                "used": used,
                "plan_valid": plan_valid,
                "fallback": fallback,
                "failure": None,
            }
        return {
            "status": "complete",
            "pending": None,
            "used": used,
            "plan_valid": plan_valid,
            "fallback": fallback,
            "failure": None,
        }

    def _make_request(self, task: Task, stage: str, attempt_no: int, used: dict) -> PromptRequest:
        """Build the prompt for one stage of a task.

        Args:
            task: The task.
            stage: The stage to prompt for.
            attempt_no: The attempt number.
            used: The attempts already used for earlier stages.

        Returns:
            The request.
        """
        plan_text, plan_attempt_id = None, None
        if stage == "rewrite" and task.strategy in ("B", "C"):
            plan_attempt_id = used["plan"]["attempt_id"]
            plan_text = used["plan"]["plan_text_used"]
        prompt = self.prompts.render(task.strategy, stage, task.text, task.style, plan_text)
        return PromptRequest(
            prompt_id=f"{task.task_id}|{stage}|a{attempt_no}",
            task_id=task.task_id,
            source_id=task.source_id,
            style=task.style,
            strategy=task.strategy,
            stage=stage,
            attempt_no=attempt_no,
            prompt_text=prompt,
            template_id=self.prompts.template_id(task.strategy, stage),
            prompt_sha256=sha256_text(prompt),
            plan_attempt_id=plan_attempt_id,
            is_fallback=stage == "fallback_rewrite",
        )

    def next_request(self) -> PromptRequest | None:
        """Give the next prompt to send.

        Tasks already in progress (a plan waiting for its rewrite, or a retry)
        come first, so a two-stage task is finished before a new one starts.

        Returns:
            The request, or ``None`` when every task is finished.
        """
        by_task = self._attempts_by_task()
        started, fresh = [], []
        for task in self.tasks:
            state = self.task_state(task, by_task.get(task.task_id, []))
            if state["pending"] is None:
                continue
            (started if state["status"] == "in_progress" else fresh).append((task, state))
        if not (started or fresh):
            return None
        task, state = (started or fresh)[0]
        return self._make_request(task, *state["pending"], used=state["used"])

    def pending_request(self, prompt_id: str) -> PromptRequest:
        """Rebuild the request that is currently pending for a task.

        Args:
            prompt_id: The prompt ID a response is being saved for.

        Returns:
            The pending request.

        Raises:
            KeyError: If the task is unknown.
            ValueError: If the task is finished or a different prompt is pending
                (for example, the response was already saved).
        """
        task_id = prompt_id.split("|")[0]
        task = self.task_by_id.get(task_id)
        if task is None:
            raise KeyError(f"unknown task in prompt id {prompt_id!r}")
        state = self.task_state(task)
        if state["pending"] is None:
            raise ValueError(f"{task_id} is already {state['status']}; nothing to save")
        request = self._make_request(task, *state["pending"], used=state["used"])
        if request.prompt_id != prompt_id:
            raise ValueError(
                f"{prompt_id} is not the pending prompt for this task (pending: {request.prompt_id})"
            )
        return request

    def submit(
        self,
        prompt_id: str,
        raw_response: str | None,
        status: str | None = None,
        note: str = "",
        backend: str | None = None,
        extra: dict | None = None,
    ) -> dict:
        """Save one response as an attempt.

        With ``status=None`` the status is worked out from the response. A C
        plan that fails the plan check is saved with status ``invalid_plan``.
        For a usable plan or rewrite, the plan text or cleaned rewrite is saved
        next to the raw response.

        Args:
            prompt_id: The pending prompt the response answers.
            raw_response: The model's response, unchanged.
            status: A status set by the model connection (for example ``truncated``).
            note: A free-text note, for example an error message.
            backend: How the model was reached; defaults to the session's.
            extra: Additional details from the model connection (token counts, IDs).

        Returns:
            The saved attempt.

        Raises:
            RuntimeError: If no session is active.
            ValueError: For an unknown status or a prompt that is not pending.
        """
        if self.session is None:
            raise RuntimeError("start or resume a session before saving responses")
        request = self.pending_request(prompt_id)
        raw_response = raw_response if raw_response is not None else ""
        suggested = classify_response(raw_response)
        status = status or suggested
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        record = {
            "record_type": "attempt",
            "attempt_id": uuid.uuid4().hex[:12],
            "prompt_id": request.prompt_id,
            "task_id": request.task_id,
            "stage": request.stage,
            "attempt_no": request.attempt_no,
            "model_key": self.model_key,
            "phase": self.phase,
            "prompt_version": self.version,
            "template_id": request.template_id,
            "prompt_text": request.prompt_text,
            "prompt_sha256": request.prompt_sha256,
            "plan_attempt_id": request.plan_attempt_id,
            "is_fallback": request.is_fallback,
            "raw_response": raw_response,
            "response_sha256": sha256_text(raw_response),
            "status": status,
            "status_source": "collector" if status != suggested else "auto",
            "suggested_status": suggested,
            "note": note,
            "collected_at_utc": utc_now(),
            "local_date": datetime.now().strftime("%Y-%m-%d"),
            "session_id": self.session["session_id"],
            "model_label_visible": self.session.get("model_label_visible"),
            "backend": backend or self.session.get("backend"),
        }
        if extra:
            record["extra"] = extra
        if request.stage == "plan" and status == "ok":
            if request.strategy == "C":
                check = validate_plan(raw_response)
                record["plan_validation"] = check.to_dict()
                if not check.structure_valid:
                    record["status"] = "invalid_plan"
                record["plan_text_used"] = check.json_text if check.structure_valid else None
            else:
                record["plan_text_used"] = raw_response.strip()
        if request.stage in ("rewrite", "fallback_rewrite") and status == "ok":
            text, steps, flags = extract_rewrite(raw_response)
            record.update(extracted_rewrite=text, extraction_steps=steps, extraction_flags=flags)
        append_jsonl(self.attempts_path, record)
        self.attempts.append(record)
        self.export_outputs()
        log = logger.warning if record["status"] != "ok" else logger.debug
        log("%s: %s", record["prompt_id"], record["status"])
        return record

    def summary(self) -> dict:
        """Count tasks by status.

        Returns:
            Counts of tasks (complete, failed, in progress, not started),
            attempts recorded, expected attempts, plan failures, and fallbacks.
        """
        by_task = self._attempts_by_task()
        counts = {"not_started": 0, "in_progress": 0, "complete": 0, "failed": 0}
        fallbacks = plan_failures = 0
        for task in self.tasks:
            state = self.task_state(task, by_task.get(task.task_id, []))
            counts[state["status"]] += 1
            fallbacks += state["fallback"]
            plan_failures += state["plan_valid"] is False
        return {
            "run": str(self.dir),
            "tasks": len(self.tasks),
            **counts,
            "submissions_recorded": len(self.attempts),
            "expected_submissions_without_retries_or_fallbacks": sum(
                len(STRATEGY_STAGES[t.strategy]) for t in self.tasks
            ),
            "c_plan_failures": plan_failures,
            "fallbacks": fallbacks,
        }

    def log_summary(self) -> None:
        """Log a one-line progress report."""
        s = self.summary()
        logger.info(
            "%s: %d/%d tasks finished (complete %d, failed %d, in progress %d, not started %d); "
            "%d submissions recorded; C plan failures %d",
            s["run"],
            s["complete"] + s["failed"],
            s["tasks"],
            s["complete"],
            s["failed"],
            s["in_progress"],
            s["not_started"],
            s["submissions_recorded"],
            s["c_plan_failures"],
        )

    def _output_row(self, task: Task, attempts: list[dict]) -> dict:
        """Build the ``outputs.csv`` row of one task.

        Args:
            task: The task.
            attempts: Its attempts.

        Returns:
            The row, with every column of ``OUTPUT_COLUMNS``.
        """
        state = self.task_state(task, attempts)
        plan = state["used"].get("plan")
        rewrite = state["used"].get("fallback_rewrite" if state["fallback"] else "rewrite")
        is_c = task.strategy == "C" and plan is not None
        na = "NA (no plan stage)" if task.strategy == "A" else None
        check = (plan or {}).get("plan_validation") or {}
        return {
            "output_id": f"{task.task_id}-{rewrite['attempt_id']}" if rewrite else None,
            "task_id": task.task_id,
            "model_key": task.model_key,
            "phase": task.phase,
            "sentence_id": task.source_id,
            "split": task.split,
            "source_family": task.source_family,
            "source_type": task.source_type,
            "original_text": task.text,
            "target_style": task.style,
            "strategy": task.strategy,
            "collection_status": {"not_started": "not_collected"}.get(state["status"], state["status"]),
            "failure_reason": state["failure"],
            "model_label_visible": (rewrite or plan or {}).get("model_label_visible"),
            "prompt_version": self.version,
            "planning_prompt": plan["prompt_text"] if plan else na,
            "plan_raw_response": plan["raw_response"] if plan else na,
            "plan_text_used": plan.get("plan_text_used") if plan else na,
            "plan_status": plan["status"] if plan else na,
            "plan_json_syntax_valid": check.get("syntax_valid") if is_c else "NA",
            "plan_json_structure_valid": check.get("structure_valid") if is_c else "NA",
            "plan_json_location": check.get("json_location") if is_c else "NA",
            "plan_validation_errors": "; ".join(check.get("errors", [])) if is_c else "NA",
            "plan_validation_warnings": "; ".join(check.get("warnings", [])) if is_c else "NA",
            "plan_n_events": check.get("n_events") if is_c else "NA",
            "plan_word_count": len(plan["raw_response"].split()) if plan else "NA",
            "fallback_used": state["fallback"],
            "rewriting_prompt": rewrite["prompt_text"] if rewrite else None,
            "raw_response": rewrite["raw_response"] if rewrite else None,
            "extracted_rewrite": rewrite.get("extracted_rewrite") if rewrite else None,
            "extraction_steps": "; ".join(rewrite.get("extraction_steps", [])) if rewrite else None,
            "extraction_flags": "; ".join(rewrite.get("extraction_flags", [])) if rewrite else None,
            "plan_collected_at_utc": plan["collected_at_utc"] if plan else na,
            "collected_at_utc": rewrite["collected_at_utc"] if rewrite else None,
            "rewrite_attempt_no": rewrite["attempt_no"] if rewrite else None,
            "n_attempts_total": len(attempts),
            "n_failed_attempts": sum(a["status"] in COLLECTION_FAILURES for a in attempts),
            "session_ids": ";".join(sorted({a["session_id"] for a in attempts})),
            "backend": (rewrite or plan or {}).get("backend"),
            "notes": " | ".join(a["note"] for a in attempts if a.get("note")),
        }

    def output_rows(self) -> list[dict]:
        """Build one ``outputs.csv`` row per task, in task order.

        Returns:
            The rows, including tasks not collected yet.
        """
        by_task = self._attempts_by_task()
        return [self._output_row(task, by_task.get(task.task_id, [])) for task in self.tasks]

    def export_outputs(self) -> Path:
        """Write ``outputs.csv`` and ``attempts.csv`` from the recorded attempts.

        ``outputs.csv`` is written to a temporary file first and then renamed,
        so it is never left half-written.

        Returns:
            The path of ``outputs.csv``.
        """
        path = self.dir / "outputs.csv"
        tmp = path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=self.OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(self.output_rows())
        tmp.replace(path)
        with open(self.dir / "attempts.csv", "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=self.ATTEMPT_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.attempts)
        return path


Generate = Callable[[str], object]


def run_with_backend(
    run: CollectionRun,
    generate: Generate,
    backend_name: str,
    max_requests: int | None = None,
) -> dict:
    """Send every pending prompt of a run to a model and save the responses.

    ``generate(prompt)`` returns either the response text or a dictionary with
    ``text``, an optional ``status`` (for example ``truncated``), and optional
    ``extra`` details. An exception from ``generate`` is saved as an
    ``interface_error`` attempt and retried under the retry rule. A
    ``PauseCollection`` exception stops the run without saving anything.

    Args:
        run: The run, with an active session.
        generate: The function that calls the model.
        backend_name: How the model is reached, saved with every attempt.
        max_requests: Stop after this many prompts (``None`` means no limit).

    Returns:
        The run summary.
    """
    sent = 0
    while max_requests is None or sent < max_requests:
        request = run.next_request()
        if request is None:
            break
        extra, status, note = None, None, ""
        try:
            result = generate(request.prompt_text)
            if isinstance(result, dict):
                raw, status, extra = result.get("text", ""), result.get("status"), result.get("extra")
            else:
                raw = result
        except PauseCollection as exc:
            logger.warning("paused before %s: %s", request.prompt_id, exc)
            break
        except Exception as exc:  # noqa: BLE001 - every failure is recorded, never hidden
            raw, status, note = "", "interface_error", repr(exc)[:500]
        run.submit(request.prompt_id, raw, status=status, note=note, backend=backend_name, extra=extra)
        sent += 1
        if sent % 10 == 0:
            run.log_summary()
    if sent % 10 != 0 or sent == 0:
        run.log_summary()
    return run.summary()
