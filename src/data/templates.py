LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
ID_TO_LABEL = {i: name for name, i in LABEL_TO_ID.items()}

INSTRUCTION = (
    "Classify the emotion of the following text into one of: "
    "sadness, joy, love, anger, fear, surprise."
)


def get_label_text(label_id):
    return ID_TO_LABEL[int(label_id)]


def build_input(text, paradigm="dir", label_context="excl",
                label_id=None, is_training=True,
                model_type="encoder", projection="lab"):
    if paradigm not in ("dir", "inst"):
        raise ValueError(f"Unknown paradigm: {paradigm}")
    if label_context not in ("excl", "incl"):
        raise ValueError(f"Unknown label_context: {label_context}")
    if projection not in ("lab", "voc"):
        raise ValueError(f"Unknown projection: {projection}")

    if paradigm == "inst":
        base = f"{INSTRUCTION} Text: {text}"
    else:
        base = text

    if projection == "voc":
        if model_type == "encoder":
            base = base + " The emotion is [MASK]."
        elif model_type == "decoder":
            base = base + " The emotion is"
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    include_label = (
        label_context == "incl"
        and is_training
        and label_id is not None
    )
    if include_label:
        label_text = get_label_text(label_id)
        if projection == "voc" and model_type == "encoder":
            base = base.replace("[MASK]", label_text)
        elif projection == "voc" and model_type == "decoder":
            base = base + f" {label_text}"
        else:  
            base = base + f" Label: {label_text}"

    return base


def build_eval_input(text, paradigm="dir",
                     model_type="encoder", projection="lab"):"
    return build_input(
        text, paradigm=paradigm, label_context="excl",
        label_id=None, is_training=False,
        model_type=model_type, projection=projection,
    )


if __name__ == "__main__":
    example = "i feel so happy today"
    for projection in ("lab", "voc"):
        for paradigm in ("dir", "inst"):
            for label_context in ("excl", "incl"):
                train_text = build_input(
                    example, paradigm=paradigm,
                    label_context=label_context, label_id=1,
                    is_training=True, model_type="encoder",
                    projection=projection,
                )
                eval_text = build_eval_input(
                    example, paradigm=paradigm,
                    model_type="encoder", projection=projection,
                )
                print(f"{projection}/{paradigm}/{label_context}")
                print(f"  train: {train_text}")
                print(f"  eval:  {eval_text}")
