"""
Save example leaf images for the Gradio gallery
and the per-class examples shown after a prediction.
"""

from leafapp.config import ROOT
from leafapp.data import DEFAULT_FRACTION, DEFAULT_SEED, load_subset, split

classes = [
    "Tomato___healthy",
    "Tomato___Leaf_Mold",
    "Apple___Apple_scab",
    "Corn___Common_rust",
    "Potato___Late_blight",
    "Grape___Black_rot",
]


def main():
    folder = ROOT / "app" / "gallery"
    folder.mkdir(parents=True, exist_ok=True)

    # Use the default subset and seed so regenerating the gallery picks the same test images.
    data = load_subset(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED)
    train, val, test = split(data, seed=DEFAULT_SEED)

    class_names = test.features["label"].names

    # Save the first test image for each of the selected gallery classes.
    for name in classes:
        label = class_names.index(name)

        for row in test:
            if row["label"] == label:
                filename = name.replace("___", "_").lower() + ".jpg"
                row["image"].convert("RGB").save(folder / filename)
                print("Saved:", filename)
                break


def save_class_examples(per_class=3):
    data = load_subset(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED)
    train, _, _ = split(data, seed=DEFAULT_SEED)  # Train split

    class_names = train.features["label"].names
    labels = train["label"]

    for label, name in enumerate(class_names):
        if name == "Background_without_leaves":
            continue

        indices = []
        for i in range(len(labels)):
            if labels[i] == label:
                indices.append(i)
            if len(indices) == per_class:
                break

        class_folder = ROOT / "app" / "class_examples" / name
        class_folder.mkdir(parents=True, exist_ok=True)

        num = 0
        for index in indices:
            num += 1
            train[index]["image"].convert("RGB").save(class_folder / f"{num}.jpg")
            
        print("Saved:", name)


if __name__ == "__main__":
    main()
    save_class_examples()
