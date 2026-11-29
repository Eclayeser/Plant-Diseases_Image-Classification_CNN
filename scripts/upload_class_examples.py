"""
Upload app/class_examples/ to a ClearML Dataset. Run once, by hand.

Afterwards, paste the printed ID into deployment/class_examples.lock.json
as "class_examples_dataset_id".
"""
from leafapp.config import ROOT
from leafapp.tracking import upload_dataset_to_clearml

CLASS_EXAMPLES_DIR = ROOT / "app" / "class_examples"


def main():
    if not any(CLASS_EXAMPLES_DIR.glob("*/*.jpg")):
        raise FileNotFoundError(
            f"No images in {CLASS_EXAMPLES_DIR}. Run: python -m scripts.save_example_images"
        )

    dataset_id = upload_dataset_to_clearml(
        CLASS_EXAMPLES_DIR,
        name="class-examples",
        tags=["@task-type:class-examples"],
        description="3 images per leaf class from the train split of "
                    "load_subset(fraction=0.2, seed=42), split(seed=42).",
    )
    print(f"Uploaded class examples. Dataset ID: {dataset_id}")


if __name__ == "__main__":
    main()
