"""Check how the pinned class examples are downloaded and replaced."""

import json

import pytest

from scripts import fetch_class_examples_from_clearml as fetch


def patch_fetch(monkeypatch, tmp_path, download):
    """Point the script at a temporary lock file and folder, and replace the ClearML download."""
    lock_file = tmp_path / "class_examples.lock.json"
    lock_file.write_text(json.dumps({"dataset_id": "ds-1"}), encoding="utf-8")
    target = tmp_path / "class_examples"
    monkeypatch.setattr(fetch, "LOCK_FILE", lock_file)
    monkeypatch.setattr(fetch, "CLASS_EXAMPLES_DIR", target)
    monkeypatch.setattr(fetch, "download_dataset_from_clearml", download)
    return target


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_fetch_replaces_folder_with_pinned_dataset(tmp_path, monkeypatch):
    """The folder ends up with exactly the pinned dataset's files, and old files are removed."""
    downloaded = tmp_path / "cache"
    write_file(downloaded / "Tomato___healthy" / "1.jpg", b"new")
    requested = []

    def fake_download(dataset_id):
        requested.append(dataset_id)
        return downloaded

    target = patch_fetch(monkeypatch, tmp_path, fake_download)
    write_file(target / "Old_class" / "1.jpg", b"stale")

    fetch.main()

    assert requested == ["ds-1"], "Should download the dataset pinned in the lock file"
    files = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    assert files == ["Tomato___healthy/1.jpg"]


def test_fetch_keeps_existing_images_when_download_fails(tmp_path, monkeypatch):
    """If ClearML can't be reached, the images already on disk are kept."""
    def failing_download(dataset_id):
        raise ValueError("ClearML unavailable")

    target = patch_fetch(monkeypatch, tmp_path, failing_download)
    write_file(target / "Tomato___healthy" / "1.jpg", b"old")

    with pytest.raises(ValueError):
        fetch.main()

    assert (target / "Tomato___healthy" / "1.jpg").read_bytes() == b"old"
    