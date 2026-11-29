"""Tests for downloading and verifying the data files (no network needed)."""

import hashlib

import pytest

from style_transfer.download import (
    RUN_FILE_NAMES,
    RemoteFile,
    download_files,
    load_run_files,
    rating_file_names,
    register_ratings,
    register_runs,
    sha256_file,
)

CONTENT = b"hello data\n"
GOOD = RemoteFile("file.txt", "drive-id", hashlib.sha256(CONTENT).hexdigest(), "a test file")


class FakeDrive:
    """Stands in for Google Drive and counts downloads."""

    def __init__(self, content: bytes = CONTENT):
        """Serve ``content`` for every file ID."""
        self.content = content
        self.calls = 0

    def __call__(self, drive_id, output):
        """Save the content to ``output``."""
        self.calls += 1
        output.write_bytes(self.content)


def test_sha256_file(tmp_path):
    """Sha256 file."""
    path = tmp_path / "f"
    path.write_bytes(CONTENT)
    assert sha256_file(path) == hashlib.sha256(CONTENT).hexdigest()


def test_download_verifies_and_saves(tmp_path):
    """Download verifies and saves."""
    drive = FakeDrive()
    paths = download_files(tmp_path / "raw", files=(GOOD,), downloader=drive)
    assert paths == [tmp_path / "raw" / "file.txt"]
    assert paths[0].read_bytes() == CONTENT and drive.calls == 1


def test_verified_files_are_not_downloaded_again(tmp_path):
    """Verified files are not downloaded again."""
    drive = FakeDrive()
    download_files(tmp_path, files=(GOOD,), downloader=drive)
    download_files(tmp_path, files=(GOOD,), downloader=drive)
    assert drive.calls == 1
    download_files(tmp_path, files=(GOOD,), downloader=drive, force=True)
    assert drive.calls == 2


def test_changed_local_file_is_replaced(tmp_path):
    """Changed local file is replaced."""
    (tmp_path / "file.txt").write_bytes(b"edited by hand")
    drive = FakeDrive()
    download_files(tmp_path, files=(GOOD,), downloader=drive)
    assert drive.calls == 1 and (tmp_path / "file.txt").read_bytes() == CONTENT


def test_wrong_fingerprint_is_rejected_and_nothing_is_kept(tmp_path):
    """Wrong fingerprint is rejected and nothing is kept."""
    with pytest.raises(ValueError, match="does not match"):
        download_files(tmp_path, files=(GOOD,), downloader=FakeDrive(b"something else"))
    assert list(tmp_path.iterdir()) == []


def make_run(runs_dir, model_key, run_name="pilot__v2"):
    """Create a local run folder with the five run files."""
    folder = runs_dir / model_key / run_name
    folder.mkdir(parents=True)
    for name in RUN_FILE_NAMES:
        (folder / name).write_text(f"{model_key} {name}", encoding="utf-8")
    return folder


def drive_listing(model_key, run_name="pilot__v2", skip=None):
    """A fake Drive listing for one uploaded run."""
    return lambda folder_id: [
        (f"id-{name}", f"runs/{model_key}/{run_name}/{name}") for name in RUN_FILE_NAMES if name != skip
    ]


def test_register_runs_records_drive_ids_and_fingerprints(tmp_path):
    """Register runs records drive IDs and fingerprints."""
    make_run(tmp_path / "runs", "qwen")
    registry = tmp_path / "registry.json"
    entries = register_runs(tmp_path / "runs", "qwen", registry, drive_listing("qwen"))
    assert len(entries) == 5 and entries[0].name == "qwen/pilot__v2/attempts.jsonl"
    assert entries[0].drive_id == "id-attempts.jsonl"
    assert entries[0].sha256 == sha256_file(tmp_path / "runs" / "qwen" / "pilot__v2" / "attempts.jsonl")
    assert load_run_files(registry) == tuple(sorted(entries, key=lambda f: f.name))


def test_registering_again_replaces_only_that_models_entries(tmp_path):
    """Registering again replaces only that models entries."""
    make_run(tmp_path / "runs", "qwen")
    make_run(tmp_path / "runs", "llama")
    registry = tmp_path / "registry.json"
    register_runs(tmp_path / "runs", "qwen", registry, drive_listing("qwen"))
    register_runs(tmp_path / "runs", "llama", registry, drive_listing("llama"))
    register_runs(tmp_path / "runs", "qwen", registry, drive_listing("qwen"))
    names = [f.name for f in load_run_files(registry)]
    assert len(names) == 10 and sum(n.startswith("qwen/") for n in names) == 5


def test_register_runs_requires_the_upload(tmp_path):
    """Register runs requires the upload."""
    make_run(tmp_path / "runs", "qwen")
    with pytest.raises(ValueError, match="upload it first"):
        register_runs(
            tmp_path / "runs", "qwen", tmp_path / "r.json", drive_listing("qwen", skip="outputs.csv")
        )
    with pytest.raises(FileNotFoundError):
        register_runs(tmp_path / "runs", "llama", tmp_path / "r.json", drive_listing("llama"))


def test_registered_runs_download_into_their_folders(tmp_path):
    """Registered runs download into their folders."""
    files = (RemoteFile("qwen/pilot__v2/attempts.jsonl", "id", GOOD.sha256, "x"),)
    download_files(tmp_path / "runs", files=files, downloader=FakeDrive())
    assert (tmp_path / "runs" / "qwen" / "pilot__v2" / "attempts.jsonl").read_bytes() == CONTENT


def test_the_registry_lists_the_gemini_runs():
    """The registry lists the gemini runs."""
    names = [f.name for f in load_run_files()]
    for phase in ("pilot__v2", "dev__v2", "test__v2"):
        assert all(f"gemini_api/{phase}/{n}" in names for n in RUN_FILE_NAMES)


def test_register_ratings_records_the_three_rating_files(tmp_path):
    """Register ratings records the three rating files."""
    folder = tmp_path / "ratings" / "qwen" / "test"
    folder.mkdir(parents=True)
    names = rating_file_names("qwen", "test")
    for name in names:
        (folder / name).write_text(name, encoding="utf-8")
    listing = lambda folder_id: [(f"id-{n}", f"ratings/qwen/test/{n}") for n in names]  # noqa: E731
    entries = register_ratings(tmp_path / "ratings", "qwen", "test", tmp_path / "r.json", listing)
    assert [e.name for e in entries] == [f"qwen/test/{n}" for n in names]
    with pytest.raises(ValueError, match="upload it first"):
        register_ratings(tmp_path / "ratings", "qwen", "test", tmp_path / "r.json", lambda folder_id: [])
