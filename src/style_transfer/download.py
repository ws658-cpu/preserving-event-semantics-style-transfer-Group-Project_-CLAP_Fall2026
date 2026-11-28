"""Download the project data from Google Drive and verify its integrity.

The data files are not stored in the repository. Each file is fetched from the
shared Google Drive folder by its file ID and checked against a SHA-256
fingerprint, so every user works with byte-identical data.
"""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/18czxn6mX67qf-tmNS1UV3iO47o18Xxpg"


@dataclass(frozen=True)
class RemoteFile:
    """A data file stored in the shared Google Drive folder.

    Attributes:
        name: File name, used both on Drive and on disk.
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


def download_data(
    raw_dir: Path,
    force: bool = False,
    files: tuple[RemoteFile, ...] = DATA_FILES,
    downloader: Downloader = gdown_download,
) -> list[Path]:
    """Download every data file into ``raw_dir`` and verify its fingerprint.

    Files that are already present with the right fingerprint are kept, unless
    ``force`` is set.

    Args:
        raw_dir: Folder that receives the files.
        force: Download again even when a verified copy exists.
        files: The files to fetch.
        downloader: Function that saves one Drive file to a path.

    Returns:
        The paths of the verified files.

    Raises:
        ValueError: If a downloaded file does not match its fingerprint.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for remote in files:
        target = raw_dir / remote.name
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
