"""Download the project data and collected runs from Google Drive and verify them.

Neither the data files nor the collected model outputs are stored in the
repository. Each file is fetched from the shared Google Drive folder by its
file ID and checked against a SHA-256 fingerprint, so every user works with
byte-identical files.
"""

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.resources import files as package_files
from pathlib import Path

logger = logging.getLogger(__name__)

DRIVE_FOLDER_ID = "18czxn6mX67qf-tmNS1UV3iO47o18Xxpg"
DRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}"
RUNS_REGISTRY = Path(str(package_files("style_transfer"))) / "config" / "runs_registry.json"
RATINGS_REGISTRY = Path(str(package_files("style_transfer"))) / "config" / "ratings_registry.json"
RUN_FILE_NAMES = ("attempts.jsonl", "sessions.jsonl", "run_manifest.json", "outputs.csv", "attempts.csv")


@dataclass(frozen=True)
class RemoteFile:
    """A data file stored in the shared Google Drive folder.

    Attributes:
        name: Path of the file relative to the download folder, as on Drive.
        drive_id: Google Drive file ID.
        sha256: Expected SHA-256 fingerprint of the file contents.
        description: What the file contains.
    """

    name: str
    drive_id: str
    sha256: str
    description: str


DATA_FILES = (
    RemoteFile(
        name="inputs_80.jsonl",
        drive_id="1vEHxITsky2GWZ0yZmp4nanczl5aEtMsL",
        sha256="1ec617e7f867bb712afb78a10e789e8c431c60b0028c53070d2d34e5e27cbdf4",
        description="the 80 source passages",
    ),
    RemoteFile(
        name="Final_Gold_Annotations_2026-11-22.xlsx",
        drive_id="1vjisMCzPto1eg7bE47u4eY4Yh6nr90nd",
        sha256="8dbbb6a1a86cb03cc317c729154afe0e45e1f4856c208cd9fc8f22056afd2589",
        description="the final gold event annotations",
    ),
)


Downloader = Callable[[str, Path], None]
DriveLister = Callable[[str], list[tuple[str, str]]]


def load_run_files(registry: Path = RUNS_REGISTRY) -> tuple[RemoteFile, ...]:
    """Read the registered run files.

    Args:
        registry: The registry file.

    Returns:
        One ``RemoteFile`` per registered run file; empty if there is no registry.
    """
    if not registry.exists():
        return ()
    return tuple(RemoteFile(**entry) for entry in json.loads(registry.read_text(encoding="utf-8")))


def gdown_list(folder_id: str) -> list[tuple[str, str]]:
    """List every file in a public Google Drive folder, including subfolders.

    Args:
        folder_id: The Drive folder ID.

    Returns:
        ``(drive_id, path inside the folder)`` for every file.
    """
    import gdown

    listing = gdown.download_folder(id=folder_id, skip_download=True, quiet=True)
    return [(item.id, item.path) for item in listing or []]


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 fingerprint of a file.

    Args:
        path: File to read.

    Returns:
        The hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def gdown_download(drive_id: str, output: Path) -> None:
    """Download one Google Drive file with gdown.

    Args:
        drive_id: Google Drive file ID.
        output: Where to save the file.

    Raises:
        RuntimeError: If gdown could not download the file.
    """
    import gdown

    if gdown.download(id=drive_id, output=str(output), quiet=True) is None:
        raise RuntimeError(
            f"could not download Google Drive file {drive_id}; "
            f"check that {DRIVE_FOLDER_URL} is shared publicly"
        )


def download_files(
    target_dir: Path,
    force: bool = False,
    files: tuple[RemoteFile, ...] = DATA_FILES,
    downloader: Downloader = gdown_download,
) -> list[Path]:
    """Download files into ``target_dir`` and verify their fingerprints.

    Files that are already present with the right fingerprint are kept, unless
    ``force`` is set.

    Args:
        target_dir: Folder that receives the files (subfolders are created).
        force: Download again even when a verified copy exists.
        files: The files to fetch (default: the data files).
        downloader: Function that saves one Drive file to a path.

    Returns:
        The paths of the verified files.

    Raises:
        ValueError: If a downloaded file does not match its fingerprint.
    """
    paths = []
    for remote in files:
        target = target_dir / remote.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not force and sha256_file(target) == remote.sha256:
            logger.info("%s already present and verified", remote.name)
            paths.append(target)
            continue
        logger.info("downloading %s (%s)", remote.name, remote.description)
        partial = target.with_name(target.name + ".part")
        downloader(remote.drive_id, partial)
        found = sha256_file(partial)
        if found != remote.sha256:
            partial.unlink()
            raise ValueError(
                f"{remote.name}: fingerprint {found} does not match the expected {remote.sha256}"
            )
        partial.replace(target)
        logger.info("%s verified", remote.name)
        paths.append(target)
    return paths


def register_files(
    local_root: Path,
    drive_prefix: str,
    relative_paths: list[str],
    owner: str,
    description: str,
    registry: Path,
    lister: DriveLister = gdown_list,
    folder_id: str = DRIVE_FOLDER_ID,
) -> list[RemoteFile]:
    """Add uploaded files to a registry so others can download them.

    Each file must exist locally under ``local_root`` and on Drive under
    ``<drive_prefix>/``. It is matched with its Drive ID, fingerprinted from the
    local copy, and written to the registry; earlier entries starting with
    ``<owner>/`` are replaced.

    Args:
        local_root: The local folder the paths are relative to.
        drive_prefix: The Drive folder that mirrors ``local_root`` (``runs`` or ``ratings``).
        relative_paths: The files, relative to ``local_root``.
        owner: The first path part shared by the entries to replace (the model key).
        description: Description stored with each entry.
        registry: The registry file.
        lister: Function that lists the Drive folder.
        folder_id: The shared Drive folder ID.

    Returns:
        The registered files.

    Raises:
        ValueError: If a file is missing locally or on Drive.
    """
    on_drive = {path: drive_id for drive_id, path in lister(folder_id)}
    new_entries = []
    for relative in relative_paths:
        local = local_root / relative
        if not local.exists():
            raise ValueError(f"{local} is missing locally")
        drive_id = on_drive.get(f"{drive_prefix}/{relative}")
        if drive_id is None:
            raise ValueError(f"{drive_prefix}/{relative} is not in the shared Drive folder; upload it first")
        new_entries.append(RemoteFile(relative, drive_id, sha256_file(local), description))
    kept = [f for f in load_run_files(registry) if not f.name.startswith(f"{owner}/")]
    entries = sorted(kept + new_entries, key=lambda f: f.name)
    registry.write_text(json.dumps([asdict(f) for f in entries], indent=2) + "\n", encoding="utf-8")
    logger.info("registered %d files for %s in %s", len(new_entries), owner, registry.name)
    return new_entries


def register_runs(
    runs_dir: Path,
    model_key: str,
    registry: Path = RUNS_REGISTRY,
    lister: DriveLister = gdown_list,
    folder_id: str = DRIVE_FOLDER_ID,
) -> list[RemoteFile]:
    """Add one model's uploaded runs to the registry so others can download them.

    Every run folder of the model in ``runs_dir`` must have been uploaded to
    ``runs/<model_key>/<run folder>/`` in the shared Drive folder.

    Args:
        runs_dir: The local runs folder.
        model_key: The model whose runs are registered.
        registry: The registry file.
        lister: Function that lists the Drive folder.
        folder_id: The shared Drive folder ID.

    Returns:
        The registered files.

    Raises:
        FileNotFoundError: If the model has no local runs.
        ValueError: If a run file is missing locally or on Drive.
    """
    run_dirs = sorted(d for d in (runs_dir / model_key).glob("*__*") if d.is_dir())
    if not run_dirs:
        raise FileNotFoundError(f"no run folders found in {runs_dir / model_key}")
    paths = [f"{model_key}/{d.name}/{name}" for d in run_dirs for name in RUN_FILE_NAMES]
    return register_files(runs_dir, "runs", paths, model_key, f"{model_key} run", registry, lister, folder_id)


def rating_file_names(model_key: str, phase: str) -> list[str]:
    """Name the shared rating files of one model and phase.

    Args:
        model_key: The model.
        phase: The phase.

    Returns:
        The filled rating sheet, the private mapping, and the filled plan review.
    """
    return [
        f"rating_sheet_{model_key}_{phase}_filled.xlsx",
        "PRIVATE_blind_mapping.csv",
        f"plan_review_{model_key}_{phase}_filled.xlsx",
    ]


def register_ratings(
    ratings_dir: Path,
    model_key: str,
    phase: str,
    registry: Path = RATINGS_REGISTRY,
    lister: DriveLister = gdown_list,
    folder_id: str = DRIVE_FOLDER_ID,
) -> list[RemoteFile]:
    """Add one model's finished ratings to the ratings registry.

    The three files of ``rating_file_names`` must be in
    ``<ratings_dir>/<model_key>/<phase>/`` and uploaded to
    ``ratings/<model_key>/<phase>/`` in the shared Drive folder.

    Args:
        ratings_dir: The local ratings folder.
        model_key: The model.
        phase: The phase.
        registry: The registry file.
        lister: Function that lists the Drive folder.
        folder_id: The shared Drive folder ID.

    Returns:
        The registered files.
    """
    paths = [f"{model_key}/{phase}/{name}" for name in rating_file_names(model_key, phase)]
    description = f"{model_key} {phase} ratings"
    return register_files(ratings_dir, "ratings", paths, model_key, description, registry, lister, folder_id)
