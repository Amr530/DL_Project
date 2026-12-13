"""Classification metrics used for validation and final testing."""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.data.templates import LABELS


def calculate_metrics(y_true, y_pred, label_names=LABELS):
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(label_names))),
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(label_names)
    }
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(label_names)))
        ).tolist(),
        "per_class": per_class,
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(label_names))),
            target_names=list(label_names),
            output_dict=True,
            zero_division=0,
        ),
    }
