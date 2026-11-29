"""Prompt templates: loading, filling, fingerprinting, and freezing.

Each prompt version is a folder in ``templates/`` holding plain-text templates
with ``{{placeholders}}`` plus ``shared.json`` (the style definitions and the
rules repeated in every rewrite prompt). The same templates serve every model,
which is what makes the model runs comparable.

Freezing a version writes ``FROZEN.json`` with the SHA-256 fingerprint of every
template, ``shared.json``, and the experiment configuration. Test-phase
collection refuses to start unless the version is frozen and those files still
match their fingerprints.
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(str(files("style_transfer")))
TEMPLATES_DIR = PACKAGE_DIR / "templates"
CONFIG_PATH = PACKAGE_DIR / "config" / "experiment.json"
CONFIG_KEY = "config/experiment.json"

STRATEGIES = ("A", "B", "C")
STYLES = ("plain", "professional")

# (strategy, stage) -> template file. The fallback deliberately reuses the
# strategy-A template: an invalid strategy-C plan falls back to direct rewriting.
TEMPLATE_FILES = {
    ("A", "rewrite"): "A_rewrite.txt",
    ("B", "plan"): "B_plan.txt",
    ("B", "rewrite"): "B_rewrite.txt",
    ("C", "plan"): "C_plan.txt",
    ("C", "rewrite"): "C_rewrite.txt",
    ("C", "fallback_rewrite"): "A_rewrite.txt",
}

# the stages each strategy goes through, in order
STRATEGY_STAGES = {"A": ("rewrite",), "B": ("plan", "rewrite"), "C": ("plan", "rewrite")}


def sha256_text(text: str) -> str:
    """Compute the SHA-256 fingerprint of a text.

    Args:
        text: The text.

    Returns:
        The hexadecimal digest of its UTF-8 bytes.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load the experiment configuration.

    Args:
        path: The configuration file.

    Returns:
        The configuration as a dictionary.
    """
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


class PromptSet:
    """All templates of one prompt version, ready to be filled in.

    Attributes:
        version: The version name, for example ``v2``.
        dir: The folder holding the version's files.
        config: The experiment configuration.
        shared: Style names, style definitions, and the shared rules.
        templates: Template text for every (strategy, stage).
        plan_words: The approximate plan length requested in B and C plans.
    """

    def __init__(
        self,
        version: str | None = None,
        templates_dir: Path = TEMPLATES_DIR,
        config_path: Path = CONFIG_PATH,
    ):
        """Load a prompt version.

        Args:
            version: The version to load; ``None`` means the active version
                named in the experiment configuration.
            templates_dir: The folder that contains one folder per version.
            config_path: The experiment configuration file.

        Raises:
            FileNotFoundError: If the version folder does not exist.
        """
        self.config_path = config_path
        self.config = load_config(config_path)
        self.version = version or self.config["prompt_version"]
        self.dir = templates_dir / self.version
        if not self.dir.is_dir():
            raise FileNotFoundError(f"no prompt folder {self.dir}")
        with open(self.dir / "shared.json", encoding="utf-8") as fp:
            self.shared = json.load(fp)
        self.templates = {
            key: (self.dir / name).read_text(encoding="utf-8") for key, name in TEMPLATE_FILES.items()
        }
        self.plan_words = self.config["plan_length_instruction_words"]
        logger.debug("loaded prompt version %s from %s", self.version, self.dir)

    def template_id(self, strategy: str, stage: str) -> str:
        """Name the template used for a strategy and stage.

        Args:
            strategy: ``A``, ``B``, or ``C``.
            stage: ``plan``, ``rewrite``, or ``fallback_rewrite``.

        Returns:
            An identifier such as ``v2/C_plan.txt``.
        """
        return f"{self.version}/{TEMPLATE_FILES[(strategy, stage)]}"

    def render(
        self,
        strategy: str,
        stage: str,
        passage: str,
        style: str | None = None,
        plan: str | None = None,
    ) -> str:
        """Fill a template to produce the exact prompt sent to a model.

        Plan prompts take only the passage: they never mention the target style.
        Rewrite prompts add the style; B and C rewrite prompts also add the
        model's own plan, inserted unchanged.

        Args:
            strategy: ``A``, ``B``, or ``C``.
            stage: ``plan``, ``rewrite``, or ``fallback_rewrite``.
            passage: The source passage.
            style: ``plain`` or ``professional`` (needed for rewrite stages).
            plan: The model's plan (needed for B and C rewrites).

        Returns:
            The prompt text.

        Raises:
            ValueError: If the combination is unknown or something needed is missing.
        """
        if (strategy, stage) not in self.templates:
            raise ValueError(f"no template for strategy {strategy!r} stage {stage!r}")
        needs_style = stage != "plan"
        if needs_style and style not in self.shared["style_names"]:
            raise ValueError(f"style must be one of {list(self.shared['style_names'])}, got {style!r}")
        needs_plan = stage == "rewrite" and strategy in ("B", "C")
        if needs_plan and not (plan and plan.strip()):
            raise ValueError("this rewrite prompt needs the model's plan")
        values = {
            "passage": passage,
            "plan_words": str(self.plan_words),
            "preservation_rule": self.shared["preservation_rule"],
            "output_rule": self.shared["output_rule"],
            "plan": (plan or "").strip(),
        }
        if needs_style:
            values["style_name"] = self.shared["style_names"][style]
            values["style_definition"] = self.shared["style_definitions"][style]
        text = self.templates[(strategy, stage)]
        for key, value in values.items():
            text = text.replace("{{" + key + "}}", value)
        if "{{" in text:
            raise ValueError(f"unfilled placeholder in {self.template_id(strategy, stage)}")
        return text.strip() + "\n"

    def file_hashes(self) -> dict[str, str]:
        """Fingerprint the files that determine the prompts.

        Returns:
            SHA-256 fingerprints of every template, ``shared.json``, and the
            experiment configuration.
        """
        names = sorted({*TEMPLATE_FILES.values(), "shared.json"})
        hashes = {name: sha256_text((self.dir / name).read_text(encoding="utf-8")) for name in names}
        hashes[CONFIG_KEY] = sha256_text(self.config_path.read_text(encoding="utf-8"))
        return hashes

    @property
    def frozen_path(self) -> Path:
        """The freeze record of this version."""
        return self.dir / "FROZEN.json"

    def is_frozen(self) -> bool:
        """Tell whether this version has a freeze record.

        Returns:
            ``True`` if ``FROZEN.json`` exists.
        """
        return self.frozen_path.exists()

    def verify_frozen(self) -> None:
        """Check that the version is frozen and its prompt files are unchanged.

        Every file that determines the prompts is compared with its recorded
        fingerprint. The v2 record also lists the Gemini collection documents
        and model settings as they were at freeze time; those belong to the
        Gemini collection record and are not re-checked here.

        Raises:
            RuntimeError: If the version is not frozen or a file has changed.
        """
        if not self.is_frozen():
            raise RuntimeError(
                f"prompt version {self.version} is not frozen; freeze it before collecting test outputs"
            )
        recorded = json.loads(self.frozen_path.read_text(encoding="utf-8"))["file_sha256"]
        current = self.file_hashes()
        changed = sorted(name for name, digest in current.items() if recorded.get(name) != digest)
        if changed:
            raise RuntimeError(
                f"frozen prompt files changed since freezing: {changed}; "
                "create a new version instead of editing a frozen one"
            )
        logger.info("prompt version %s is frozen and unchanged", self.version)


def freeze_version(
    version: str,
    note: str = "",
    templates_dir: Path = TEMPLATES_DIR,
    config_path: Path = CONFIG_PATH,
) -> Path:
    """Freeze a prompt version before the test run.

    Freezing an already frozen version only verifies it; the record is never
    overwritten.

    Args:
        version: The version to freeze.
        note: Why and when it was frozen.
        templates_dir: The folder that contains one folder per version.
        config_path: The experiment configuration file.

    Returns:
        The path of the freeze record.
    """
    prompts = PromptSet(version, templates_dir, config_path)
    if prompts.is_frozen():
        prompts.verify_frozen()
        return prompts.frozen_path
    record = {
        "prompt_version": version,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "file_sha256": prompts.file_hashes(),
        "config_snapshot": prompts.config,
    }
    prompts.frozen_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    logger.info("froze prompt version %s", version)
    return prompts.frozen_path
