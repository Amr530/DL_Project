"""Reusable evaluation entry point for classification models."""

import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import calculate_metrics
from src.training.losses import extract_loss_and_logits


def evaluate_model(model, dataset, collator, batch_size=16, num_workers=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
    )
    targets, predictions = [], []
    total_loss, loss_batches = 0.0, 0

    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            model_inputs = {
                key: value
                for key, value in batch.items()
                if key in {"input_ids", "attention_mask", "labels"}
            }
            outputs = model(**model_inputs)
            loss, logits = extract_loss_and_logits(outputs)
            batch_targets = batch.get("class_labels", batch.get("labels"))
            if batch_targets is None:
                raise ValueError("Evaluation batch is missing class labels.")
            targets.extend(batch_targets.detach().cpu().tolist())
            predictions.extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
            if loss is not None:
                total_loss += float(loss.detach().float().cpu())
                loss_batches += 1

    metrics = calculate_metrics(targets, predictions)
    metrics["loss"] = total_loss / loss_batches if loss_batches else None
    return metrics
