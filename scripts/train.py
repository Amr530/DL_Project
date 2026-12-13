"""Run one model/experiment pair using the repository's LoRA pipeline."""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import yaml
from datasets import load_dataset

from src.data.dataset import EmotionCollator, EmotionDataset
from src.data.decoder_collator import DecoderCollator
from src.data.decoder_dataset import DecoderDataset
from src.data.preprocess import preprocess_dataset_dict
from src.data.templates import LABELS
from src.models.decoder import (
    DecoderClassifier,
    load_decoder_sequence_classifier,
    load_decoder_tokenizer,
)
from src.training.lora import apply_lora, print_trainable_parameters
from src.training.trainer import LoRATrainer
from src.utils.seed import set_seed
from src.utils.logging import save_json


def read_yaml(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def merge_dicts(*items):
    merged = {}
    for item in items:
        for key, value in item.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = merge_dicts(merged[key], value)
            else:
                merged[key] = value
    return merged


def load_csv_splits(dataset_dir):
    dataset_dir = Path(dataset_dir)
    files = {
        split: str(dataset_dir / f"{split}.csv")
        for split in ("train", "validation", "test")
    }
    missing = [path for path in files.values() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Processed CSV split(s) not found: " + ", ".join(missing)
        )
    return load_dataset("csv", data_files=files)


def build_model(model_cfg, experiment_cfg, dtype):
    architecture = model_cfg["architecture"]
    projection = experiment_cfg["projection"]
    model_name = model_cfg["name"]

    if architecture != "decoder":
        raise ValueError(f"Unknown model architecture: {architecture}")

    tokenizer = load_decoder_tokenizer(model_name)
    if projection == "lab":
        model, tokenizer = load_decoder_sequence_classifier(
            model_name=model_name,
            tokenizer=tokenizer,
            num_labels=len(LABELS),
            torch_dtype=dtype,
        )
        task_type, model_attribute = "seq_cls", None
    elif projection == "voc":
        model = DecoderClassifier(
            model_name=model_name,
            tokenizer=tokenizer,
            torch_dtype=dtype,
        )
        task_type, model_attribute = "causal_lm", "model"
    else:
        raise ValueError(f"Unknown projection: {projection}")

    lora_cfg = experiment_cfg["lora"]
    model, resolved_lora = apply_lora(
        model,
        r=lora_cfg.get("r", 8),
        alpha=lora_cfg.get("alpha", 32),
        dropout=lora_cfg.get("dropout", 0.1),
        target_modules=lora_cfg.get("target_modules", "auto"),
        task_type=task_type,
        modules_to_save=lora_cfg.get("modules_to_save", "auto"),
        model_attribute=model_attribute,
    )
    return model, tokenizer, resolved_lora


def build_datasets(dataset_dict, tokenizer, model_cfg, experiment_cfg, max_length):
    processed, reports = preprocess_dataset_dict(dataset_dict)
    projection = experiment_cfg["projection"]
    paradigm = experiment_cfg["paradigm"]
    label_context = experiment_cfg["label_context"]

    if projection == "voc":
        train_dataset = DecoderDataset(
            processed["train"], tokenizer, max_length=max_length,
            paradigm=paradigm, label_context=label_context, is_training=True,
        )
        validation_dataset = DecoderDataset(
            processed["validation"], tokenizer, max_length=max_length,
            paradigm=paradigm, label_context=label_context, is_training=False,
        )
        collator = DecoderCollator(tokenizer)
    else:
        common = {
            "paradigm": paradigm,
            "label_context": label_context,
            "max_len": max_length,
        }
        train_dataset = EmotionDataset(
            processed["train"], tokenizer, is_training=True, **common
        )
        validation_dataset = EmotionDataset(
            processed["validation"], tokenizer, is_training=False, **common
        )
        collator = EmotionCollator(tokenizer)

    return train_dataset, validation_dataset, collator, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen"], default="qwen")
    parser.add_argument("--experiment", choices=[
        "exp01_lab_dir_excl", "exp02_lab_dir_incl",
        "exp03_lab_inst_excl", "exp04_lab_inst_incl",
        "exp05_voc_dir_excl", "exp06_voc_dir_incl",
        "exp07_voc_inst_excl", "exp08_voc_inst_incl",
    ], required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Optional small subset for a quick pipeline smoke test.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    args = parser.parse_args()

    model_file = "qwen2.5-0.5b.yaml"
    config = merge_dicts(
        read_yaml(PROJECT_ROOT / "configs/baseline.yaml"),
        read_yaml(PROJECT_ROOT / "configs/models" / model_file),
        read_yaml(PROJECT_ROOT / "configs/experiments" / f"{args.experiment}.yaml"),
    )
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    set_seed(seed)

    if args.dataset_dir:
        config["dataset_dir"] = args.dataset_dir
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        config["training"]["learning_rate"] = args.learning_rate
    if args.lora_r is not None:
        config["lora"]["r"] = args.lora_r

    device = "cuda" if torch.cuda.is_available() else "cpu"
    requested_dtype = config.get("torch_dtype", "float16")
    dtype = torch.float16 if device == "cuda" and requested_dtype == "float16" else torch.float32
    if device == "cpu":
        config["training"]["fp16"] = False

    print("=" * 72)
    print(f"Model: {config['name']} ({config['architecture']})")
    print(f"Experiment: {args.experiment}")
    print(
        f"Projection={config['projection']} | Paradigm={config['paradigm']} | "
        f"Label context={config['label_context']}"
    )
    print(f"Device: {device} | Seed: {seed}")
    print("=" * 72)

    model, tokenizer, resolved_lora = build_model(config, config, dtype)
    # Trainable weights must be float32, or GradScaler fails under fp16.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    print_trainable_parameters(model)

    dataset_dict = load_csv_splits(config["dataset_dir"])
    train_dataset, validation_dataset, collator, preprocessing_report = build_datasets(
        dataset_dict,
        tokenizer,
        config,
        config,
        int(config.get("max_length", 128)),
    )

    if args.max_train_samples:
        count = min(args.max_train_samples, len(train_dataset))
        train_dataset = torch.utils.data.Subset(train_dataset, range(count))
        print(f"SMOKE TEST: using {count} training samples.")

    output_dir = (
        Path(config["output_dir"])
        / args.model
        / args.experiment
        / f"seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "model": config["name"],
            "architecture": config["architecture"],
            "experiment": args.experiment,
            "projection": config["projection"],
            "paradigm": config["paradigm"],
            "label_context": config["label_context"],
            "seed": seed,
            "lora": resolved_lora,
            "training": config["training"],
            "preprocessing": preprocessing_report,
        },
        output_dir / "experiment_config.json",
    )

    trainer = LoRATrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        config=config["training"],
        output_dir=output_dir,
        collator=collator,
        seed=seed,
    )
    trainer.train()
    print(f"Training completed. Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
