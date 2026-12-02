"""Save a grid showing a test image under every corruption, for the SGP-74 write-up."""
from leafapp.config import ROOT
from leafapp.data import DEFAULT_FRACTION, DEFAULT_SEED, load_subset, split
from leafapp.eval_plots import plot_and_save_corruption_examples

EXAMPLE_CLASS = "Tomato___Early_blight"
OUTPUT_PATH = ROOT / "documents" / "experiments" / "SGP-74" / "corruption_examples.png"


def main():
    """Take the first test image of EXAMPLE_CLASS and save its corruption grid."""
    _, _, test = split(load_subset(fraction=DEFAULT_FRACTION, seed=DEFAULT_SEED), seed=DEFAULT_SEED)
    label = test.features["label"].names.index(EXAMPLE_CLASS)
    image = next(row["image"] for row in test if row["label"] == label).convert("RGB")
    plot_and_save_corruption_examples(image, OUTPUT_PATH)
    print(f"Saved corruption examples to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()