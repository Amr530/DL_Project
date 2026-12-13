"""Loss utilities for classification and vocabulary-space experiments."""

import torch.nn.functional as F


def classification_loss(class_logits, class_labels):
    return F.cross_entropy(class_logits.float(), class_labels.long())


def extract_loss_and_logits(outputs):
    """Normalize outputs from Hugging Face models and repository wrappers."""
    if isinstance(outputs, dict):
        loss = outputs.get("loss")
        logits = outputs.get("class_logits", outputs.get("logits"))
    else:
        loss = getattr(outputs, "loss", None)
        logits = getattr(outputs, "class_logits", None)
        if logits is None:
            logits = getattr(outputs, "logits", None)
    if logits is None:
        raise ValueError("The model output does not contain class logits.")
    return loss, logits
