import argparse
from collections import Counter

from datasets import load_dataset


DATASET_NAME = "dair-ai/emotion"
DATASET_CONFIG = "split"
EXPECTED_SIZES = {"train": 16000, "validation": 2000, "test": 2000}


def load_emotion():
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG)

    for split, expected in EXPECTED_SIZES.items():
        actual = len(ds[split])
        if actual != expected:
            raise ValueError(
                f"Split '{split}' has {actual} examples, "
                f"expected {expected}. Do not continue with a "
                f"different split."
            )
        labels = set(ds[split]["label"])
        if not labels.issubset({0, 1, 2, 3, 4, 5}):
            raise ValueError(f"Unexpected labels in '{split}': {labels}")

    return ds


def print_class_counts(ds):
    names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    for split in ["train", "validation", "test"]:
        counts = Counter(ds[split]["label"])
        print(f"\n{split}: {len(ds[split])} examples")
        for label_id, name in enumerate(names):
            print(f"  {label_id} {name}: {counts.get(label_id, 0)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw",
                        help="Folder to save the raw dataset to")
    args = parser.parse_args()

    ds = load_emotion()
    print_class_counts(ds)
    ds.save_to_disk(args.output)
    print(f"\nSaved raw dataset to {args.output}")


if __name__ == "__main__":
    main()
