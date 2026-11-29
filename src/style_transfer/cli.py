"""Command-line interface: ``style-transfer <command> [options]``.

Commands are registered in ``build_parser`` and carried out by the matching
``cmd_*`` function.
"""

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .logging_setup import configure_logging

logger = logging.getLogger(__name__)


def cmd_download_files(args: argparse.Namespace) -> int:
    """Download the data files from Google Drive and verify them.

    Args:
        args: Parsed arguments (``data_dir``, ``force``).

    Returns:
        The exit code.
    """
    from .data import DataPaths
    from .download import download_files

    paths = DataPaths(Path(args.data_dir))
    download_files(paths.raw_dir, force=args.force)
    logger.info("data ready in %s", paths.raw_dir)
    return 0


def cmd_download_runs(args: argparse.Namespace) -> int:
    """Download the collected model runs from Google Drive and verify them.

    Args:
        args: Parsed arguments (``runs_dir``, ``force``).

    Returns:
        The exit code.
    """
    from .download import download_files, load_run_files

    download_files(Path(args.runs_dir), force=args.force, files=load_run_files())
    logger.info("runs ready in %s", args.runs_dir)
    return 0


def cmd_register_runs(args: argparse.Namespace) -> int:
    """Register one model's uploaded runs so that ``download-runs`` can fetch them.

    Args:
        args: Parsed arguments (``runs_dir``, ``model_key``).

    Returns:
        The exit code.
    """
    from .download import register_runs

    register_runs(Path(args.runs_dir), args.model_key)
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    """Validate the downloaded data and export the gold annotations.

    Args:
        args: Parsed arguments (``data_dir``).

    Returns:
        The exit code.
    """
    from .data import DataPaths, prepare_data

    for line in prepare_data(DataPaths(Path(args.data_dir))):
        logger.info(line)
    return 0


def cmd_show_prompt(args: argparse.Namespace) -> int:
    """Print the exact prompt for a passage, strategy, and stage.

    Args:
        args: Parsed arguments (``text``, ``strategy``, ``stage``, ``style``,
            ``plan_file``, ``prompt_version``).

    Returns:
        The exit code.
    """
    from .prompts import PromptSet

    plan = Path(args.plan_file).read_text(encoding="utf-8") if args.plan_file else None
    prompts = PromptSet(args.prompt_version)
    print(prompts.render(args.strategy, args.stage, args.text, args.style, plan), end="")
    return 0


def cmd_verify_prompts(args: argparse.Namespace) -> int:
    """Check that a prompt version is frozen and unchanged.

    Args:
        args: Parsed arguments (``prompt_version``).

    Returns:
        The exit code.
    """
    from .prompts import PromptSet

    PromptSet(args.prompt_version).verify_frozen()
    return 0


def cmd_freeze_prompts(args: argparse.Namespace) -> int:
    """Freeze a prompt version.

    Args:
        args: Parsed arguments (``prompt_version``, ``note``).

    Returns:
        The exit code.
    """
    from .prompts import freeze_version

    logger.info("freeze record: %s", freeze_version(args.prompt_version, args.note))
    return 0


def cmd_check_plan(args: argparse.Namespace) -> int:
    """Check a saved strategy-C plan response and report the result.

    Args:
        args: Parsed arguments (``file``).

    Returns:
        0 if the plan is usable, 1 if it would trigger the fallback.
    """
    from .plans import validate_plan

    check = validate_plan(Path(args.file).read_text(encoding="utf-8"))
    logger.info(
        "valid: %s (JSON found in %s, %d events)", check.structure_valid, check.json_location, check.n_events
    )
    for error in check.errors:
        logger.error("%s", error)
    for warning in check.warnings:
        logger.warning("%s", warning)
    return 0 if check.structure_valid else 1


def cmd_status(args: argparse.Namespace) -> int:
    """Report the progress of a collection run and refresh its tables.

    Args:
        args: Parsed arguments (``model_key``, ``phase``, ``runs_dir``,
            ``data_dir``, ``prompt_version``).

    Returns:
        The exit code.
    """
    from .collection import CollectionRun
    from .data import DataPaths, load_sources

    sources = load_sources(DataPaths(Path(args.data_dir)).sources)
    run = CollectionRun(args.model_key, args.phase, sources, Path(args.runs_dir), args.prompt_version)
    run.log_summary()
    return 0


def make_backend(args: argparse.Namespace):
    """Create the model connection chosen on the command line.

    Args:
        args: Parsed arguments of the ``run`` command.

    Returns:
        The connection.
    """
    if args.backend == "gemini":
        from .backends import GeminiAPIBackend

        return GeminiAPIBackend(
            model=args.gemini_model,
            thinking_level=args.thinking_level,
            max_output_tokens=args.max_output_tokens,
        )
    from .backends import HFChatBackend

    return HFChatBackend(args.hf_model_id, revision=args.revision, max_new_tokens=args.max_new_tokens)


def cmd_run(args: argparse.Namespace) -> int:
    """Collect one phase for one model.

    Args:
        args: Parsed arguments of the ``run`` command.

    Returns:
        0 when every task is finished, 1 when tasks remain (for example after a pause).
    """
    from .collection import CollectionRun, run_with_backend
    from .data import DataPaths, load_sources

    if args.backend == "hf" and not (args.hf_model_id and args.model_key):
        raise ValueError("--backend hf needs --hf-model-id and --model-key")
    model_key = args.model_key or "gemini_api"
    sources = load_sources(DataPaths(Path(args.data_dir)).sources)
    run = CollectionRun(model_key, args.phase, sources, Path(args.runs_dir), args.prompt_version)
    backend = make_backend(args)
    run.start_session(backend.model_label, backend=backend.name, **backend.settings())
    logger.info("collecting %s with %s", run.dir, backend.model_label)
    summary = run_with_backend(run, backend, backend.name, max_requests=args.max_requests)
    return 0 if summary["complete"] + summary["failed"] == summary["tasks"] else 1


def show_result(result, show_plan: bool = False, as_json: bool = False) -> None:
    """Print a rewrite result for the user.

    Args:
        result: The ``RewriteResult``.
        show_plan: Also print the internal plan.
        as_json: Print every detail as JSON instead.
    """
    import json

    if as_json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return
    for note in result.notes:
        logger.warning("%s", note)
    if show_plan and result.plan:
        print(f"plan:\n{result.plan}\n")
    if result.ok:
        print(result.rewrite)
    else:
        logger.error("%s", result.failure)


def cmd_rewrite(args: argparse.Namespace) -> int:
    """Rewrite one passage, or passages typed one after another.

    Args:
        args: Parsed arguments of the ``rewrite`` command.

    Returns:
        0 if every rewrite succeeded, 1 otherwise.
    """
    from .tool import DEFAULT_STRATEGY, StyleTransferTool

    if args.backend == "hf" and not args.hf_model_id:
        raise ValueError("--backend hf needs --hf-model-id")
    tool = StyleTransferTool(make_backend(args), args.strategy or DEFAULT_STRATEGY, args.prompt_version)
    if args.text:
        result = tool.rewrite(args.text, args.style)
        show_result(result, args.show_plan, args.json)
        return 0 if result.ok else 1
    print(f"Type a passage and press Enter for a {args.style} rewrite. Press Enter on an empty line to stop.")
    all_ok = True
    while text := input("> ").strip():
        result = tool.rewrite(text, args.style)
        show_result(result, args.show_plan, args.json)
        all_ok = all_ok and result.ok
    return 0 if all_ok else 1


def find_outputs(runs_dir: Path, phase: str, version: str, models: list[str] | None) -> list[Path]:
    """Find the ``outputs.csv`` of every run of a phase.

    Args:
        runs_dir: The folder holding the runs.
        phase: ``pilot``, ``dev``, or ``test``.
        version: The prompt version of the runs.
        models: Only these model keys; ``None`` means every model with that run.

    Returns:
        The paths, sorted by model.

    Raises:
        FileNotFoundError: If no run is found.
    """
    if models:
        candidates = [runs_dir / m / f"{phase}__{version}" / "outputs.csv" for m in models]
        missing = [str(p) for p in candidates if not p.exists()]
        if missing:
            raise FileNotFoundError(f"no outputs.csv at {missing}")
        return candidates
    found = sorted(runs_dir.glob(f"*/{phase}__{version}/outputs.csv"))
    if not found:
        raise FileNotFoundError(
            f"no {phase}__{version} runs in {runs_dir}; run `style-transfer download-runs`"
        )
    return found


def cmd_diagnostics(args: argparse.Namespace) -> int:
    """Compute the automatic diagnostics of a phase for every model.

    Args:
        args: Parsed arguments (``phase``, ``models``, ``runs_dir``, ``data_dir``,
            ``out_dir``, ``prompt_version``).

    Returns:
        The exit code.
    """
    import pandas as pd

    from .data import DataPaths, load_sources
    from .diagnostics import Diagnostician, copy_rates_by_source_type, summarize_diagnostics
    from .prompts import PromptSet

    version = PromptSet(args.prompt_version).version
    outputs = find_outputs(Path(args.runs_dir), args.phase, version, args.models)
    sources = load_sources(DataPaths(Path(args.data_dir)).sources)
    out_dir = Path(args.out_dir)
    table = out_dir / f"diagnostics_{args.phase}.csv"
    Diagnostician(sources).run(outputs, table)
    summary = summarize_diagnostics(table)
    summary.to_csv(out_dir / f"diagnostics_summary_{args.phase}.csv", index=False)
    copies = copy_rates_by_source_type(table, sources)
    copies.to_csv(out_dir / f"copy_rates_by_source_type_{args.phase}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False))
        print()
        print(copies.to_string(index=False))
    logger.info("tables written to %s", out_dir)
    return 0


def cmd_rating_sheet(args: argparse.Namespace) -> int:
    """Build the blind rating sheet, the private mapping, and the gold reference for one model.

    Args:
        args: Parsed arguments (``model_key``, ``phase``, ``rater``, ``runs_dir``,
            ``data_dir``, ``out_dir``, ``overwrite``, ``prompt_version``).

    Returns:
        The exit code.

    Raises:
        FileExistsError: If a sheet already exists and ``--overwrite`` is not given.
    """
    from .data import DataPaths, load_gold
    from .prompts import PromptSet
    from .rating import build_rating_sheet, export_gold_reference, read_table

    version = PromptSet(args.prompt_version).version
    outputs = find_outputs(Path(args.runs_dir), args.phase, version, [args.model_key])[0]
    out_dir = Path(args.out_dir) / args.model_key / args.phase
    existing = out_dir / f"rating_sheet_{args.model_key}_{args.phase}.xlsx"
    if existing.exists() and not args.overwrite:
        raise FileExistsError(f"{existing} already exists; use --overwrite only if it holds no ratings")
    paths = build_rating_sheet(outputs, out_dir, args.rater)
    gold = load_gold(DataPaths(Path(args.data_dir)).gold_csv)
    sentence_ids = {r["sentence_id"] for r in read_table(outputs)}
    reference = export_gold_reference(gold, out_dir, sentence_ids)
    logger.info("rate: %s (or %s)", paths["xlsx"], paths["csv"])
    logger.info("gold meaning records: %s; rubric: docs/RATING_RUBRIC.md", reference)
    logger.info("do not open %s while rating", paths["mapping"])
    return 0


def cmd_check_ratings(args: argparse.Namespace) -> int:
    """Check that a filled rating sheet is complete and valid.

    Args:
        args: Parsed arguments (``sheet``, ``mapping``).

    Returns:
        0 if the sheet is ready, 1 if problems were found.
    """
    from .rating import check_rating_sheet

    mapping = Path(args.mapping) if args.mapping else Path(args.sheet).with_name("PRIVATE_blind_mapping.csv")
    problems = check_rating_sheet(Path(args.sheet), mapping if mapping.exists() else None)
    for problem in problems[:50]:
        logger.error("%s", problem)
    if len(problems) > 50:
        logger.error("... and %d more problems", len(problems) - 50)
    if problems:
        return 1
    logger.info("%s is complete and valid", args.sheet)
    return 0


def cmd_plan_review_sheet(args: argparse.Namespace) -> int:
    """Build the plan-review sheet from a filled rating sheet.

    Args:
        args: Parsed arguments (``model_key``, ``phase``, ``sheet``, ``runs_dir``,
            ``out_dir``, ``prompt_version``).

    Returns:
        The exit code.

    Raises:
        ValueError: If the rating sheet is not complete.
    """
    from .prompts import PromptSet
    from .rating import build_plan_review_sheet, check_rating_sheet

    version = PromptSet(args.prompt_version).version
    outputs = find_outputs(Path(args.runs_dir), args.phase, version, [args.model_key])[0]
    folder = Path(args.out_dir) / args.model_key / args.phase
    mapping = folder / "PRIVATE_blind_mapping.csv"
    if check_rating_sheet(Path(args.sheet), mapping):
        raise ValueError("the rating sheet is not complete yet; run check-ratings first")
    build_plan_review_sheet(
        Path(args.sheet), mapping, outputs, folder / f"plan_review_{args.model_key}_{args.phase}.csv"
    )
    return 0


def cmd_check_plan_review(args: argparse.Namespace) -> int:
    """Check a filled plan-review sheet.

    Args:
        args: Parsed arguments (``review``).

    Returns:
        0 if the review is ready, 1 if problems were found.
    """
    from .rating import check_plan_review

    problems = check_plan_review(Path(args.review))
    for problem in problems:
        logger.error("%s", problem)
    if problems:
        return 1
    logger.info("%s is complete and consistent", args.review)
    return 0


def cmd_register_ratings(args: argparse.Namespace) -> int:
    """Register one model's finished ratings uploaded to Google Drive.

    Args:
        args: Parsed arguments (``ratings_dir``, ``model_key``, ``phase``).

    Returns:
        The exit code.
    """
    from .download import register_ratings

    register_ratings(Path(args.ratings_dir), args.model_key, args.phase)
    return 0


def cmd_download_ratings(args: argparse.Namespace) -> int:
    """Download every registered model's ratings and verify them.

    Args:
        args: Parsed arguments (``ratings_dir``, ``force``).

    Returns:
        The exit code.
    """
    from .download import RATINGS_REGISTRY, download_files, load_run_files

    download_files(Path(args.ratings_dir), force=args.force, files=load_run_files(RATINGS_REGISTRY))
    logger.info("ratings ready in %s", args.ratings_dir)
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Compute the results from the filled ratings: tables, figures, and a report.

    Args:
        args: Parsed arguments (``phase``, ``models``, ``ratings_dir``, ``runs_dir``,
            ``data_dir``, ``out_dir``, ``n_boot``, ``prompt_version``).

    Returns:
        The exit code.

    Raises:
        FileNotFoundError: If no filled rating sheet is found.
    """
    from .analysis import rated_models, run_analysis
    from .data import DataPaths, load_sources
    from .prompts import PromptSet

    ratings_dir = Path(args.ratings_dir)
    models = args.models or rated_models(ratings_dir, args.phase)
    if not models:
        raise FileNotFoundError(
            f"no filled rating sheets in {ratings_dir}; run `style-transfer download-ratings`"
        )
    version = PromptSet(args.prompt_version).version
    outputs = find_outputs(Path(args.runs_dir), args.phase, version, models)
    sources = load_sources(DataPaths(Path(args.data_dir)).sources)
    tables = run_analysis(ratings_dir, outputs, models, args.phase, sources, Path(args.out_dir), args.n_boot)
    main_table = tables["by_model_strategy"]
    columns = [
        "model_key",
        "strategy",
        "n",
        "semantic_pass_rate",
        "joint_success_rate",
        "style_mean",
        "fluency_mean",
    ]
    print(main_table[columns].to_string(index=False))
    logger.info("report: %s", Path(args.out_dir) / "RESULTS.md")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with the global options and all commands.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="style-transfer",
        description="Meaning-preserving text style transfer: the tool and the experiment.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    parser.add_argument("--log-file", help="also write log messages to this file")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    data_dir = argparse.ArgumentParser(add_help=False)
    data_dir.add_argument("--data-dir", default="data", help="data folder (default: data)")

    p = commands.add_parser(
        "download-data", parents=[data_dir], help="download the data from Google Drive and verify it"
    )
    p.add_argument("--force", action="store_true", help="download again even if verified copies exist")
    p.set_defaults(func=cmd_download_files)

    p = commands.add_parser("download-runs", help="download the collected model runs from Google Drive")
    p.add_argument("--runs-dir", default="runs", help="folder holding the runs (default: runs)")
    p.add_argument("--force", action="store_true", help="download again even if verified copies exist")
    p.set_defaults(func=cmd_download_runs)

    p = commands.add_parser(
        "register-runs", help="record a model's runs uploaded to Google Drive so others can download them"
    )
    p.add_argument("--model-key", required=True, help="the model whose runs were uploaded")
    p.add_argument("--runs-dir", default="runs", help="folder holding the runs (default: runs)")
    p.set_defaults(func=cmd_register_runs)

    p = commands.add_parser(
        "prepare-data", parents=[data_dir], help="validate the data and export the gold annotations"
    )
    p.set_defaults(func=cmd_prepare_data)

    version = argparse.ArgumentParser(add_help=False)
    version.add_argument("--prompt-version", help="prompt version (default: the active one, v2)")

    p = commands.add_parser("show-prompt", parents=[version], help="print the exact prompt for a passage")
    p.add_argument("--text", required=True, help="the passage")
    p.add_argument("--strategy", choices=["A", "B", "C"], required=True)
    p.add_argument("--stage", choices=["plan", "rewrite", "fallback_rewrite"], default="rewrite")
    p.add_argument("--style", choices=["plain", "professional"], help="target style (rewrite stages)")
    p.add_argument("--plan-file", help="file holding the plan (B and C rewrite stages)")
    p.set_defaults(func=cmd_show_prompt)

    p = commands.add_parser(
        "verify-prompts", parents=[version], help="check that a prompt version is frozen and unchanged"
    )
    p.set_defaults(func=cmd_verify_prompts)

    p = commands.add_parser("freeze-prompts", help="freeze a prompt version before a test run")
    p.add_argument("--prompt-version", required=True)
    p.add_argument("--note", default="", help="why and when the version was frozen")
    p.set_defaults(func=cmd_freeze_prompts)

    p = commands.add_parser("check-plan", help="check a saved strategy-C plan response")
    p.add_argument("--file", required=True, help="text file with the model's full plan response")
    p.set_defaults(func=cmd_check_plan)

    p = commands.add_parser(
        "status", parents=[data_dir, version], help="show the progress of a run and refresh its tables"
    )
    p.add_argument("--model-key", required=True, help="the run's model name, for example gemini_api")
    p.add_argument("--phase", choices=["pilot", "dev", "test"], required=True)
    p.add_argument("--runs-dir", default="runs", help="folder holding the runs (default: runs)")
    p.set_defaults(func=cmd_status)

    model = argparse.ArgumentParser(add_help=False)
    gemini = model.add_argument_group("Gemini API")
    gemini.add_argument("--gemini-model", default="gemini-4-hydrogen")
    gemini.add_argument("--thinking-level", default="low")
    gemini.add_argument("--max-output-tokens", type=int, default=2048)
    hf = model.add_argument_group("Hugging Face (Qwen, Llama)")
    hf.add_argument("--hf-model-id", help="for example Qwen/Qwen2.5-7B-Instruct")
    hf.add_argument("--revision", help="model commit hash (recommended)")
    hf.add_argument("--max-new-tokens", type=int, default=1024)

    p = commands.add_parser("run", parents=[data_dir, version, model], help="collect one phase for one model")
    p.add_argument("--backend", choices=["gemini", "hf"], required=True, help="Gemini API or Hugging Face")
    p.add_argument("--phase", choices=["pilot", "dev", "test"], required=True)
    p.add_argument("--model-key", help="name of the run folder (default for Gemini: gemini_api)")
    p.add_argument("--runs-dir", default="runs", help="folder holding the runs (default: runs)")
    p.add_argument("--max-requests", type=int, help="stop after this many prompts")
    p.set_defaults(func=cmd_run)

    p = commands.add_parser(
        "rewrite",
        parents=[version, model],
        help="THE TOOL: rewrite a passage in plain or professional English",
    )
    p.add_argument("--text", help="the passage; leave out to type passages one after another")
    p.add_argument("--style", choices=["plain", "professional"], required=True)
    p.add_argument(
        "--strategy",
        choices=["A", "B", "C"],
        help="A direct, B fact list first, C event record first (default)",
    )
    p.add_argument("--backend", choices=["gemini", "hf"], default="gemini", help="default: gemini")
    p.add_argument("--show-plan", action="store_true", help="also print the internal plan")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.set_defaults(func=cmd_rewrite)

    p = commands.add_parser(
        "diagnostics", parents=[data_dir, version], help="automatic diagnostics of a phase for every model"
    )
    p.add_argument("--phase", choices=["pilot", "dev", "test"], required=True)
    p.add_argument("--models", nargs="+", help="only these model keys (default: every model)")
    p.add_argument("--runs-dir", default="runs", help="folder holding the runs (default: runs)")
    p.add_argument(
        "--out-dir",
        default="results/diagnostics",
        help="where to write the tables (default: results/diagnostics)",
    )
    p.set_defaults(func=cmd_diagnostics)

    ratings_dir = argparse.ArgumentParser(add_help=False)
    ratings_dir.add_argument(
        "--out-dir", default="results/ratings", help="folder for rating files (default: results/ratings)"
    )
    ratings_dir.add_argument("--runs-dir", default="runs", help="folder holding the runs (default: runs)")

    p = commands.add_parser(
        "rating-sheet",
        parents=[data_dir, version, ratings_dir],
        help="build the blind rating sheet for one model",
    )
    p.add_argument("--model-key", required=True, help="the model to rate, for example gemini_api")
    p.add_argument("--phase", choices=["pilot", "dev", "test"], default="test")
    p.add_argument("--rater", required=True, help="the rater's name or initials")
    p.add_argument(
        "--overwrite", action="store_true", help="replace an existing sheet (loses any ratings in it)"
    )
    p.set_defaults(func=cmd_rating_sheet)

    p = commands.add_parser("check-ratings", help="check that a filled rating sheet is complete and valid")
    p.add_argument("--sheet", required=True, help="the filled sheet (.xlsx or .csv)")
    p.add_argument("--mapping", help="the private mapping (default: the one next to the sheet)")
    p.set_defaults(func=cmd_check_ratings)

    p = commands.add_parser(
        "plan-review-sheet",
        parents=[version, ratings_dir],
        help="after rating: plans of failed B and C outputs",
    )
    p.add_argument("--model-key", required=True)
    p.add_argument("--phase", choices=["pilot", "dev", "test"], default="test")
    p.add_argument("--sheet", required=True, help="the filled rating sheet")
    p.set_defaults(func=cmd_plan_review_sheet)

    p = commands.add_parser("check-plan-review", help="check a filled plan-review sheet")
    p.add_argument("--review", required=True, help="the filled plan review (.xlsx or .csv)")
    p.set_defaults(func=cmd_check_plan_review)

    p = commands.add_parser(
        "register-ratings", help="record a model's finished ratings uploaded to Google Drive"
    )
    p.add_argument("--model-key", required=True)
    p.add_argument("--phase", choices=["pilot", "dev", "test"], default="test")
    p.add_argument("--ratings-dir", default="results/ratings", help="default: results/ratings")
    p.set_defaults(func=cmd_register_ratings)

    p = commands.add_parser("download-ratings", help="download the finished ratings from Google Drive")
    p.add_argument("--ratings-dir", default="results/ratings", help="default: results/ratings")
    p.add_argument("--force", action="store_true", help="download again even if verified copies exist")
    p.set_defaults(func=cmd_download_ratings)

    p = commands.add_parser(
        "analyze", parents=[data_dir, version], help="results, figures, and report from the ratings"
    )
    p.add_argument("--phase", choices=["pilot", "dev", "test"], default="test")
    p.add_argument("--models", nargs="+", help="only these model keys (default: every rated model)")
    p.add_argument("--ratings-dir", default="results/ratings", help="default: results/ratings")
    p.add_argument("--runs-dir", default="runs", help="default: runs")
    p.add_argument("--out-dir", default="results/analysis", help="default: results/analysis")
    p.add_argument("--n-boot", type=int, default=10000, help="bootstrap samples (default: 10000)")
    p.set_defaults(func=cmd_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments to parse; ``None`` means the real command line.

    Returns:
        The process exit code (0 on success, 1 on a handled error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose, log_file=args.log_file)
    if args.command is None:
        parser.print_help()
        return 0
    logger.debug("running command %s", args.command)
    try:
        return args.func(args)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
