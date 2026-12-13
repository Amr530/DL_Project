"""A compact PyTorch trainer for the repository's LoRA classification models."""

import math
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.evaluation.metrics import calculate_metrics
from src.training.losses import extract_loss_and_logits
from src.utils.logging import append_csv_row, save_json


class LoRATrainer:
    def __init__(
        self,
        model,
        tokenizer,
        train_dataset,
        validation_dataset,
        config,
        output_dir,
        collator,
        seed=42,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.config = dict(config)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.collator = collator
        self.seed = int(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.batch_size = int(self.config.get("batch_size", 8))
        self.eval_batch_size = int(self.config.get("eval_batch_size", self.batch_size))
        self.grad_accum = max(1, int(self.config.get("gradient_accumulation_steps", 1)))
        self.epochs = int(self.config.get("epochs", 10))
        self.num_workers = int(self.config.get("num_workers", 2))
        self.fp16 = bool(self.config.get("fp16", True)) and self.device.type == "cuda"
        self.max_grad_norm = float(self.config.get("max_grad_norm", 1.0))
        self.logging_steps = max(1, int(self.config.get("logging_steps", 50)))
        self.checkpoints_per_epoch = max(
            0, int(self.config.get("save_checkpoints_per_epoch", 2))
        )

        generator = torch.Generator()
        generator.manual_seed(self.seed)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.collator,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
            generator=generator,
        )
        self.validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            collate_fn=self.collator,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        learning_rate = float(self.config.get("learning_rate", 1e-4))
        weight_decay = float(self.config.get("weight_decay", 0.01))
        trainable_parameters = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_parameters:
            raise ValueError("No trainable parameters found. Check the LoRA configuration.")
        self.optimizer = AdamW(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        updates_per_epoch = math.ceil(len(self.train_loader) / self.grad_accum)
        total_steps = updates_per_epoch * self.epochs
        warmup_ratio = float(self.config.get("warmup_ratio", 0.06))
        warmup_steps = int(total_steps * warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.fp16)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.fp16)
        self.history = []
        self.best_macro_f1 = float("-inf")
        self.global_step = 0
        history_csv = self.output_dir / "training_history.csv"
        if history_csv.exists():
            history_csv.unlink()

    @staticmethod
    def _model_inputs(batch):
        accepted = {
            "input_ids",
            "attention_mask",
            "labels",
        }
        return {key: value for key, value in batch.items() if key in accepted}

    @staticmethod
    def _class_targets(batch):
        if "class_labels" in batch:
            return batch["class_labels"]
        if "labels" in batch:
            return batch["labels"]
        raise ValueError("Batch does not contain class labels for evaluation.")

    def _autocast(self):
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=self.fp16,
        )

    def _save_adapter(self, destination):
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)

        # Direct PEFT models should be saved as a whole. Repository wrappers
        # keep their PEFT backbone under a named attribute.
        if hasattr(self.model, "peft_config") and hasattr(self.model, "save_pretrained"):
            adapter_model = self.model
        elif hasattr(self.model, "model") and hasattr(self.model.model, "peft_config"):
            adapter_model = self.model.model
        else:
            adapter_model = self.model

        if not hasattr(adapter_model, "save_pretrained"):
            raise TypeError("The adapted model does not expose save_pretrained().")
        adapter_model.save_pretrained(destination)
        self.tokenizer.save_pretrained(destination)

    def _run_validation(self):
        self.model.eval()
        all_targets, all_predictions = [], []
        total_loss, loss_batches = 0.0, 0

        with torch.no_grad():
            for batch in self.validation_loader:
                batch = {
                    key: value.to(self.device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                with self._autocast():
                    outputs = self.model(**self._model_inputs(batch))
                    loss, logits = extract_loss_and_logits(outputs)

                targets = self._class_targets(batch)
                predictions = torch.argmax(logits, dim=-1)
                all_targets.extend(targets.detach().cpu().tolist())
                all_predictions.extend(predictions.detach().cpu().tolist())
                if loss is not None:
                    total_loss += float(loss.detach().float().cpu())
                    loss_batches += 1

        metrics = calculate_metrics(all_targets, all_predictions)
        metrics["loss"] = total_loss / loss_batches if loss_batches else None
        return metrics

    def _save_periodic_checkpoint(self, epoch, batch_index, total_batches):
        if self.checkpoints_per_epoch <= 0:
            return None
        if self.checkpoints_per_epoch == 1:
            milestones = {total_batches}
        else:
            milestones = {
                max(1, round(total_batches * fraction / self.checkpoints_per_epoch))
                for fraction in range(1, self.checkpoints_per_epoch + 1)
            }
        if batch_index in milestones:
            checkpoint_name = f"checkpoint-epoch-{epoch:02d}-batch-{batch_index:05d}"
            checkpoint_dir = self.output_dir / "checkpoints" / checkpoint_name
            self._save_adapter(checkpoint_dir)
            return checkpoint_dir
        return None

    def _consider_best(self, epoch, validation_metrics):
        if validation_metrics["macro_f1"] > self.best_macro_f1:
            self.best_macro_f1 = validation_metrics["macro_f1"]
            self._save_adapter(self.output_dir / "best_adapter")
            save_json(
                {
                    "best_epoch": epoch,
                    "best_validation_macro_f1": self.best_macro_f1,
                    "validation_metrics": validation_metrics,
                },
                self.output_dir / "best_model_metrics.json",
            )

    def train(self):
        print(f"Training device: {self.device}")
        print(f"Training samples: {len(self.train_dataset):,}")
        print(f"Validation samples: {len(self.validation_dataset):,}")
        print(f"Batches per epoch: {len(self.train_loader):,}")

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            epoch_batches = 0
            self.optimizer.zero_grad(set_to_none=True)

            for batch_index, batch in enumerate(self.train_loader, start=1):
                batch = {
                    key: value.to(self.device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }

                with self._autocast():
                    outputs = self.model(**self._model_inputs(batch))
                    loss, _ = extract_loss_and_logits(outputs)
                    if loss is None:
                        raise ValueError("The model did not return a training loss.")
                    scaled_loss = loss / self.grad_accum

                self.scaler.scale(scaled_loss).backward()
                epoch_loss += float(loss.detach().float().cpu())
                epoch_batches += 1

                should_update = (
                    batch_index % self.grad_accum == 0
                    or batch_index == len(self.train_loader)
                )
                if should_update:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.max_grad_norm,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

                if batch_index % self.logging_steps == 0:
                    print(
                        f"Epoch {epoch}/{self.epochs} | batch {batch_index}/{len(self.train_loader)} "
                        f"| loss {float(loss.detach().float().cpu()):.4f}"
                    )
                checkpoint_dir = self._save_periodic_checkpoint(
                    epoch, batch_index, len(self.train_loader)
                )
                if checkpoint_dir is not None:
                    checkpoint_metrics = self._run_validation()
                    save_json(checkpoint_metrics, checkpoint_dir / "validation_metrics.json")
                    self._consider_best(epoch, checkpoint_metrics)
                    self.model.train()

            validation_metrics = self._run_validation()
            record = {
                "epoch": epoch,
                "train_loss": epoch_loss / max(1, epoch_batches),
                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_macro_f1": validation_metrics["macro_f1"],
                "validation_micro_f1": validation_metrics["micro_f1"],
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "global_step": self.global_step,
            }
            self.history.append(record)
            append_csv_row(record, self.output_dir / "training_history.csv")
            save_json(self.history, self.output_dir / "training_history.json")
            save_json(validation_metrics, self.output_dir / f"validation_epoch_{epoch:02d}.json")

            print(
                f"Epoch {epoch}: train_loss={record['train_loss']:.4f}, "
                f"val_macro_f1={record['validation_macro_f1']:.4f}, "
                f"val_accuracy={record['validation_accuracy']:.4f}"
            )

            self._consider_best(epoch, validation_metrics)

        self._save_adapter(self.output_dir / "last_adapter")
        save_json(
            {
                "seed": self.seed,
                "training_config": self.config,
                "best_validation_macro_f1": self.best_macro_f1,
                "global_step": self.global_step,
            },
            self.output_dir / "run_metadata.json",
        )
        return self.history
