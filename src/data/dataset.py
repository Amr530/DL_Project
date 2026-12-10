import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from .preprocess import preprocess_dataset_dict
from .templates import build_eval_input, build_input, get_label_text


def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class EmotionDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, model_type="encoder",
                 projection="lab", paradigm="dir",
                 label_context="excl", max_len=128,
                 is_training=True):
        self.data = hf_dataset
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.projection = projection
        self.paradigm = paradigm
        self.label_context = label_context
        self.max_len = max_len
        self.is_training = is_training

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]
        label_id = int(item["label"])

        if self.is_training:
            input_text = build_input(
                text, paradigm=self.paradigm,
                label_context=self.label_context,
                label_id=label_id, is_training=True,
                model_type=self.model_type,
                projection=self.projection,
            )
        else:
            input_text = build_eval_input(
                text, paradigm=self.paradigm,
                model_type=self.model_type,
                projection=self.projection,
            )

        encoded = self.tokenizer(
            input_text, truncation=True,
            max_length=self.max_len, padding=False,
        )
        out = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": label_id,
        }

        if self.projection == "voc":
            label_text = get_label_text(label_id)

            if self.model_type == "decoder":
                label_text = " " + label_text
            label_tokens = self.tokenizer.encode(
                label_text, add_special_tokens=False
            )
            if len(label_tokens) != 1:
                raise ValueError(
                    f"Label '{label_text}' is not a single token: "
                    f"{label_tokens}. Check the tokenizer before "
                    f"training a Voc model."
                )
            out["label_token_id"] = label_tokens[0]
            if self.model_type == "encoder":
                ids = encoded["input_ids"]
                mask_id = self.tokenizer.mask_token_id
                if mask_id in ids:
                    out["mask_position"] = ids.index(mask_id)
                elif (self.is_training
                      and self.label_context == "incl"
                      and label_tokens[0] in ids):

                    out["mask_position"] = (
                        len(ids) - 1 - ids[::-1].index(label_tokens[0])
                    )
                else:
                    raise ValueError(
                        "No prediction position found in a Voc "
                        "encoder input (truncated by max_len?)."
                    )

        return out


class EmotionCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        input_ids = [b["input_ids"] for b in batch]
        attention_mask = [b["attention_mask"] for b in batch]

        padded = self.tokenizer.pad(
            {"input_ids": input_ids,
             "attention_mask": attention_mask},
            padding=True, return_tensors="pt",
        )
        labels = torch.tensor([b["labels"] for b in batch],
                              dtype=torch.long)
        out = {
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "labels": labels,
        }
        if "label_token_id" in batch[0]:
            out["label_token_id"] = torch.tensor(
                [b["label_token_id"] for b in batch],
                dtype=torch.long,
            )
        if "mask_position" in batch[0]:
            out["mask_position"] = torch.tensor(
                [b["mask_position"] for b in batch],
                dtype=torch.long,
            )
        return out


def make_datasets(dataset_dict, tokenizer, model_type,
                  projection, paradigm, label_context,
                  max_len=128):

    dataset_dict, _ = preprocess_dataset_dict(dataset_dict)
    train = EmotionDataset(
        dataset_dict["train"], tokenizer,
        model_type=model_type, projection=projection,
        paradigm=paradigm, label_context=label_context,
        max_len=max_len, is_training=True,
    )
    validation = EmotionDataset(
        dataset_dict["validation"], tokenizer,
        model_type=model_type, projection=projection,
        paradigm=paradigm, label_context=label_context,
        max_len=max_len, is_training=False,
    )
    test = EmotionDataset(
        dataset_dict["test"], tokenizer,
        model_type=model_type, projection=projection,
        paradigm=paradigm, label_context=label_context,
        max_len=max_len, is_training=False,
    )
    return {"train": train, "validation": validation, "test": test}
