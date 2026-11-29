"""Download the class example images pinned in class_examples.lock.json into app/class_examples/."""
import json
import shutil

from leafapp.config import ROOT
from leafapp.tracking import download_dataset_from_clearml

LOCK_FILE = ROOT / "deployment" / "class_examples.lock.json"
CLASS_EXAMPLES_DIR = ROOT / "app" / "class_examples"


def main():
    dataset_id = json.loads(LOCK_FILE.read_text(encoding="utf-8"))["dataset_id"]
    dataset_dir = download_dataset_from_clearml(dataset_id)

    # Replace the folder so it matches the pinned dataset exactly, with no files left from an older one
    if CLASS_EXAMPLES_DIR.exists():
        shutil.rmtree(CLASS_EXAMPLES_DIR)
    shutil.copytree(dataset_dir, CLASS_EXAMPLES_DIR, copy_function=shutil.copyfile)
    print(f"Downloaded ClearML dataset {dataset_id} to {CLASS_EXAMPLES_DIR}")


if __name__ == "__main__":
    main()
    