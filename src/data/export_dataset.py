import argparse
from pathlib import Path

from datasets import load_from_disk

from .preprocess import preprocess_dataset_dict
from .templates import ID_TO_LABEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw",
                        help="Folder saved by download.py")
    parser.add_argument("--out", default="data/processed",
                        help="Folder to write the CSV files to")
    args = parser.parse_args()

    raw = load_from_disk(args.raw)
    processed, reports = preprocess_dataset_dict(raw)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, data in processed.items():
        rows = [
            {
                "text": text,
                "label": label,
                "label_name": ID_TO_LABEL[label],
            }
            for text, label in zip(data["text"], data["label"])
        ]
        path = out_dir / f"{split}.csv"
        import csv

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["text", "label", "label_name"]
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"{split}: {len(rows)} rows -> {path}")

    print("\nCheck the sizes before pushing to GitHub:")
    for path in sorted(out_dir.glob("*.csv")):
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {path}: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
