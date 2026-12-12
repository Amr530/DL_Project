
import torch


class DecoderCollator:

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

        if tokenizer.pad_token_id is None:
            raise ValueError(
                "Tokenizer must have a pad_token_id."
            )

        self.tokenizer.padding_side = "right"

    def __call__(self, batch):

        if not batch:
            raise ValueError("Received an empty batch.")

        max_length = max(
            len(item["input_ids"])
            for item in batch
        )

        input_ids = []
        attention_masks = []
        labels = []
        class_labels = []

        for item in batch:

            padding_length = (
                max_length - len(item["input_ids"])
            )

            input_ids.append(
                item["input_ids"]
                + [self.tokenizer.pad_token_id] * padding_length
            )

            attention_masks.append(
                item["attention_mask"]
                + [0] * padding_length
            )

            labels.append(
                item["labels"]
                + [-100] * padding_length
            )

            class_labels.append(item["class_label"])

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
            "class_labels": torch.tensor(
                class_labels,
                dtype=torch.long,
            ),
        }
