"""Check that the class examples are uploaded to ClearML only when they exist."""

from unittest.mock import MagicMock

import pytest

from scripts import upload_class_examples


def patch_upload(monkeypatch, folder, dataset_id=None):
    """Point the script at folder and replace the ClearML upload with a recording stub."""
    upload = MagicMock(return_value=dataset_id)
    monkeypatch.setattr(upload_class_examples, "CLASS_EXAMPLES_DIR", folder)
    monkeypatch.setattr(upload_class_examples, "upload_dataset_to_clearml", upload)
    return upload


def test_main_refuses_to_upload_an_empty_folder(monkeypatch, tmp_path):
    upload = patch_upload(monkeypatch, tmp_path)

    with pytest.raises(FileNotFoundError, match="No images in"):
        upload_class_examples.main()

    upload.assert_not_called()


def test_main_uploads_the_examples_and_prints_the_dataset_id(monkeypatch, tmp_path, capsys):
    class_folder = tmp_path / "Tomato___healthy"
    class_folder.mkdir()
    (class_folder / "1.jpg").write_bytes(b"photo")
    upload = patch_upload(monkeypatch, tmp_path, dataset_id="dataset-id-1")

    upload_class_examples.main()

    assert upload.call_args.args == (tmp_path,)
    assert upload.call_args.kwargs["name"] == "class-examples"
    assert upload.call_args.kwargs["tags"] == ["@task-type:class-examples"]
    assert "Uploaded class examples. Dataset ID: dataset-id-1" in capsys.readouterr().out
