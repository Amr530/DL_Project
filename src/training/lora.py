"""LoRA helpers for the decoder experiments."""

from peft import LoraConfig, TaskType, get_peft_model


_TASK_TYPES = {
    "seq_cls": TaskType.SEQ_CLS,
    "causal_lm": TaskType.CAUSAL_LM,
}


def infer_target_modules(model):
    """Find the query/value projection names used by the loaded backbone."""
    suffixes = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    pair = ["q_proj", "v_proj"]
    if all(name in suffixes for name in pair):
        return pair
    raise ValueError("q_proj/v_proj not found. Set target_modules explicitly.")

def _classification_modules_to_save(model):
    suffixes = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    return ["score"] if "score" in suffixes else None

def apply_lora(
    model,
    *,
    r=8,
    alpha=32,
    dropout=0.1,
    target_modules="auto",
    task_type="seq_cls",
    modules_to_save="auto",
    model_attribute=None,
    bias="none",
):
    """Apply LoRA directly or to a backbone stored inside a task wrapper.

    model_attribute is ``model`` for the DecoderClassifier wrapper.
    """
    if task_type not in _TASK_TYPES:
        raise ValueError(f"Unsupported LoRA task_type {task_type!r}.")

    backbone = getattr(model, model_attribute) if model_attribute else model
    if target_modules == "auto":
        resolved_targets = infer_target_modules(backbone)
    elif isinstance(target_modules, str):
        resolved_targets = [part.strip() for part in target_modules.split(",") if part.strip()]
    else:
        resolved_targets = list(target_modules)

    resolved_modules_to_save = modules_to_save
    if modules_to_save == "auto":
        resolved_modules_to_save = (
            _classification_modules_to_save(backbone)
            if task_type == "seq_cls"
            else None
        )

    peft_config = LoraConfig(
        task_type=_TASK_TYPES[task_type],
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        target_modules=resolved_targets,
        modules_to_save=resolved_modules_to_save,
        bias=bias,
    )
    peft_backbone = get_peft_model(backbone, peft_config)

    if model_attribute:
        setattr(model, model_attribute, peft_backbone)
        wrapped_model = model
    else:
        wrapped_model = peft_backbone

    return wrapped_model, {
        "r": int(r),
        "alpha": int(alpha),
        "dropout": float(dropout),
        "target_modules": resolved_targets,
        "modules_to_save": resolved_modules_to_save,
        "task_type": task_type,
    }


def print_trainable_parameters(model):
    trainable = 0
    total = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    percentage = 100.0 * trainable / total if total else 0.0
    print(
        f"Trainable parameters: {trainable:,} / {total:,} "
        f"({percentage:.4f}%)"
    )
    return {"trainable": trainable, "total": total, "percentage": percentage}
