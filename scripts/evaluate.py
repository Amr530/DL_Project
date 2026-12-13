"""Evaluate a trained LoRA classification model on the test split."""

import argparse
import os
import sys
from pathlib import Path

import yaml
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from peft import PeftModel
from datasets import load_dataset

from src.models.decoder import (
    DecoderClassifier,
    load_decoder_sequence_classifier,
    load_decoder_tokenizer,
)

from src.data.dataset import EmotionDataset, EmotionCollator
from src.data.decoder_dataset import DecoderDataset
from src.data.decoder_collator import DecoderCollator
from src.data.preprocess import preprocess_dataset_dict
from src.data.templates import LABELS

from src.evaluation.evaluate import evaluate_model
from src.utils.logging import save_json


def read_yaml(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def merge_dicts(*items):
    merged = {}

    for item in items:
        for key, value in item.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = merge_dicts(merged[key], value)
            else:
                merged[key] = value

    return merged


def load_experiment_config(project_root, model_name, experiment_name):
    if model_name != "qwen":
        raise ValueError(f"Unsupported model: {model_name}")

    model_file = "qwen2.5-0.5b.yaml"

    config = merge_dicts(
        read_yaml(project_root / "configs/baseline.yaml"),
        read_yaml(project_root / "configs/models" / model_file),
        read_yaml(
            project_root / "configs/experiments" / f"{experiment_name}.yaml"
        ),
    )

    required_keys = [
        "name",
        "architecture",
        "projection",
        "paradigm",
        "label_context",
        "dataset_dir",
        "output_dir",
    ]

    missing = [key for key in required_keys if key not in config]

    if missing:
        raise ValueError(f"Missing config keys: {missing}")

    return config


def load_trained_model(config, adapter_path, dtype):
    model_name = config["name"]
    projection = config["projection"]

    tokenizer = load_decoder_tokenizer(model_name)

    if projection == "lab":
        model, tokenizer = load_decoder_sequence_classifier(
            model_name=model_name,
            tokenizer=tokenizer,
            num_labels=len(LABELS),
            torch_dtype=dtype,
        )

        model = PeftModel.from_pretrained(
            model,
            adapter_path,
        )

    elif projection == "voc":
        model = DecoderClassifier(
            model_name=model_name,
            tokenizer=tokenizer,
            torch_dtype=dtype,
        )

        model.model = PeftModel.from_pretrained(
            model.model,
            adapter_path,
        )

    else:
        raise ValueError(f"Unsupported projection: {projection}")

    return model, tokenizer


def load_test_dataset(config, tokenizer):
    dataset_dir = Path(config["dataset_dir"])

    files = {
        split: str(dataset_dir / f"{split}.csv")
        for split in ("train", "validation", "test")
    }

    missing = [
        path for path in files.values()
        if not Path(path).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Processed CSV split(s) not found: " + ", ".join(missing)
        )

    dataset_dict = load_dataset("csv", data_files=files)

    processed, reports = preprocess_dataset_dict(dataset_dict)

    projection = config["projection"]
    paradigm = config["paradigm"]
    label_context = config["label_context"]
    max_length = int(config.get("max_length", 128))

    if projection == "voc":
        test_dataset = DecoderDataset(
            processed["test"],
            tokenizer,
            max_length=max_length,
            paradigm=paradigm,
            label_context=label_context,
            is_training=False,
        )

        collator = DecoderCollator(tokenizer)

    else:
        test_dataset = EmotionDataset(
            processed["test"],
            tokenizer,
            is_training=False,
            paradigm=paradigm,
            label_context=label_context,
            max_len=max_length,
        )

        collator = EmotionCollator(tokenizer)

    return test_dataset, collator, reports


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained LoRA classification model."
    )

    parser.add_argument(
        "--model",
        choices=["qwen"],
        default="qwen",
    )

    parser.add_argument(
        "--experiment",
        required=True,
        choices=[
            "exp01_lab_dir_excl",
            "exp02_lab_dir_incl",
            "exp03_lab_inst_excl",
            "exp04_lab_inst_incl",
            "exp05_voc_dir_excl",
            "exp06_voc_dir_incl",
            "exp07_voc_inst_excl",
            "exp08_voc_inst_incl",
        ],
    )

    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args()

    config = load_experiment_config(
        PROJECT_ROOT,
        args.model,
        args.experiment,
    )

    seed = (
        args.seed
        if args.seed is not None
        else int(config.get("seed", 42))
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    requested_dtype = config.get("torch_dtype", "float16")

    dtype = (
        torch.float16
        if device.type == "cuda" and requested_dtype == "float16"
        else torch.float32
    )

    # Resolve project-relative paths.
    dataset_dir = Path(config["dataset_dir"])
    if not dataset_dir.is_absolute():
        config["dataset_dir"] = str(PROJECT_ROOT / dataset_dir)

    output_root = Path(config["output_dir"])
    if not output_root.is_absolute():
        config["output_dir"] = str(PROJECT_ROOT / output_root)

    run_dir = (
        Path(config["output_dir"])
        / args.model
        / args.experiment
        / f"seed_{seed}"
    )

    adapter_path = run_dir / "best_adapter"

    if not adapter_path.is_dir():
        raise FileNotFoundError(
            f"Best adapter not found: {adapter_path}\n"
            "Train this experiment first."
        )

    print("=" * 65)
    print(f"Model: {config['name']}")
    print(f"Experiment: {args.experiment}")
    print(f"Projection: {config['projection']}")
    print(f"Paradigm: {config['paradigm']}")
    print(f"Label context: {config['label_context']}")
    print(f"Seed: {seed}")
    print(f"Device: {device}")
    print(f"Adapter: {adapter_path}")
    print("=" * 65)

    # Load the trained model and its best adapter.
    model, tokenizer = load_trained_model(
        config,
        adapter_path,
        dtype,
    )

    # Load the test dataset.
    test_dataset, collator, preprocessing_report = load_test_dataset(
        config,
        tokenizer,
    )

    print(f"Test samples: {len(test_dataset)}")
    print("Starting final test evaluation...")

    training_config = config.get("training", {})

    metrics = evaluate_model(
        model=model,
        dataset=test_dataset,
        collator=collator,
        batch_size=int(training_config.get("eval_batch_size", 16)),
        num_workers=int(training_config.get("num_workers", 2)),
    )

    results = {
        "model": config["name"],
        "experiment": args.experiment,
        "projection": config["projection"],
        "paradigm": config["paradigm"],
        "label_context": config["label_context"],
        "seed": seed,
        "test_samples": len(test_dataset),
        "metrics": metrics,
        "preprocessing": preprocessing_report,
    }

    results_path = run_dir / "test_metrics.json"

    save_json(results, results_path)

    print("\nFinal Test Results")
    print("-" * 65)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Micro-F1: {metrics['micro_f1']:.4f}")
    print(f"Loss: {metrics['loss']}")
    print("-" * 65)
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
