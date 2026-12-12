
from torch.utils.data import Dataset

from src.data.templates import ID_TO_LABEL, build_eval_input


def build_decoder_example(
    sample,
    tokenizer,
    max_length=128,
    paradigm="dir",
):


    if max_length < 2:
        raise ValueError("max_length must be at least 2.")

    text = str(sample["text"])
    class_label = int(sample["label"])

    if class_label not in ID_TO_LABEL:
        raise ValueError(f"Unknown class label: {class_label}")

    emotion = ID_TO_LABEL[class_label]

    prompt = build_eval_input(
        text,
        paradigm=paradigm,
        model_type="decoder",
        projection="voc",
    )

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    target_ids = tokenizer.encode(
        " " + emotion,
        add_special_tokens=False,
    )

    if len(target_ids) != 1:
        raise ValueError(
            f"Emotion '{emotion}' is not a single token: {target_ids}"
        )

    prompt_ids = prompt_ids[-(max_length - 1):]

    input_ids = prompt_ids + target_ids

    labels = [-100] * len(prompt_ids) + target_ids

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "class_label": class_label,
    }


class DecoderDataset(Dataset):

    def __init__(
        self,
        hf_dataset,
        tokenizer,
        max_length=128,
        paradigm="dir",
    ):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.paradigm = paradigm

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        return build_decoder_example(
            sample=sample,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            paradigm=self.paradigm,
        )
