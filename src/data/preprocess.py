import re

from datasets import Dataset


def clean_text(text):
    if text is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned:
        return None
    return cleaned


def _cleaned_rows(split):
    return [(clean_text(t), l)
            for t, l in zip(split["text"], split["label"])]


def preprocess_dataset_dict(dataset_dict):
    rows = {s: _cleaned_rows(dataset_dict[s])
            for s in ["train", "validation", "test"]}
    eval_texts = {t for s in ["validation", "test"]
                  for t, _ in rows[s] if t is not None}

    train_labels = {}
    for text, label in rows["train"]:
        train_labels.setdefault(text, set()).add(label)

    processed, reports = {}, {}
    for split, split_rows in rows.items():
        kept, seen = [], set()
        report = {"before": len(split_rows), "dropped_empty": 0}
        if split == "train":
            report.update(dropped_leakage=0, dropped_conflict=0,
                          dropped_duplicate=0)

        for text, label in split_rows:
            if text is None:
                report["dropped_empty"] += 1
                continue
            if split == "train":
                if text in eval_texts:
                    report["dropped_leakage"] += 1
                    continue
                if len(train_labels[text]) > 1:
                    report["dropped_conflict"] += 1
                    continue
                if text in seen:
                    report["dropped_duplicate"] += 1
                    continue
                seen.add(text)
            kept.append((text, label))

        report["after"] = len(kept)
        reports[split] = report
        processed[split] = Dataset.from_dict({
            "text": [t for t, _ in kept],
            "label": [l for _, l in kept],
        })
        print(f"{split}: {report}")

    overlap = ({t for t, _ in rows["validation"]}
               & {t for t, _ in rows["test"]}) - {None}
    print(f"texts shared by validation and test: {len(overlap)}")
    return processed, reports
