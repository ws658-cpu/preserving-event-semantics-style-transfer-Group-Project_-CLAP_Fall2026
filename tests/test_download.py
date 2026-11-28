"""Tests for downloading and verifying the data files (no network needed)."""

import hashlib

import pytest

from style_transfer.download import RemoteFile, download_data, sha256_file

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
    path = tmp_path / "f"
    path.write_bytes(CONTENT)
    assert sha256_file(path) == hashlib.sha256(CONTENT).hexdigest()


def test_download_verifies_and_saves(tmp_path):
    drive = FakeDrive()
    paths = download_data(tmp_path / "raw", files=(GOOD,), downloader=drive)
    assert paths == [tmp_path / "raw" / "file.txt"]
    assert paths[0].read_bytes() == CONTENT and drive.calls == 1


def test_verified_files_are_not_downloaded_again(tmp_path):
    drive = FakeDrive()
    download_data(tmp_path, files=(GOOD,), downloader=drive)
    download_data(tmp_path, files=(GOOD,), downloader=drive)
    assert drive.calls == 1
    download_data(tmp_path, files=(GOOD,), downloader=drive, force=True)
    assert drive.calls == 2


def test_changed_local_file_is_replaced(tmp_path):
    (tmp_path / "file.txt").write_bytes(b"edited by hand")
    drive = FakeDrive()
    download_data(tmp_path, files=(GOOD,), downloader=drive)
    assert drive.calls == 1 and (tmp_path / "file.txt").read_bytes() == CONTENT


def test_wrong_fingerprint_is_rejected_and_nothing_is_kept(tmp_path):
    with pytest.raises(ValueError, match="does not match"):
        download_data(tmp_path, files=(GOOD,), downloader=FakeDrive(b"something else"))
    assert list(tmp_path.iterdir()) == []
