
import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.templates import LABELS


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B"


def load_decoder_tokenizer(model_name=DEFAULT_MODEL_NAME):

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                "Tokenizer has neither pad_token nor eos_token."
            )
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


class DecoderClassifier(nn.Module):


    def __init__(
        self,
        model_name=DEFAULT_MODEL_NAME,
        tokenizer=None,
        torch_dtype="auto",
        device_map=None,
    ):
        super().__init__()

        self.model_name = model_name

        if tokenizer is None:
            tokenizer = load_decoder_tokenizer(model_name)

        self.tokenizer = tokenizer

        model_kwargs = {"torch_dtype": torch_dtype}

        if device_map is not None:
            model_kwargs["device_map"] = device_map

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )

        self.model.config.pad_token_id = tokenizer.pad_token_id

        self.model.config.use_cache = False

        label_token_ids = []

        for label in LABELS:
            token_ids = tokenizer.encode(
                " " + label,
                add_special_tokens=False,
            )

            if len(token_ids) != 1:
                raise ValueError(
                    f"Emotion '{label}' must be represented by "
                    f"exactly one token. Got: {token_ids}"
                )

            label_token_ids.append(token_ids[0])

        if len(set(label_token_ids)) != len(LABELS):
            raise ValueError(
                "Two or more emotion labels share the same token ID."
            )

        self.register_buffer(
            "label_token_ids",
            torch.tensor(label_token_ids, dtype=torch.long),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        labels=None,
    ):


        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )

        logits = outputs.logits

        batch_size = input_ids.size(0)

        if labels is not None:
            target_mask = labels != -100

            target_counts = target_mask.sum(dim=1)

            if not torch.all(target_counts == 1):
                raise ValueError(
                    "Each sample must contain exactly one target token. "
                    f"Found: {target_counts.tolist()}"
                )

            target_positions = target_mask.long().argmax(dim=1)

            prediction_positions = target_positions - 1

            if torch.any(prediction_positions < 0):
                raise ValueError(
                    "Target token must have at least one preceding token."
                )

        else:
            sequence_lengths = attention_mask.sum(dim=1)

            if torch.any(sequence_lengths == 0):
                raise ValueError("An input sequence cannot be empty.")

            prediction_positions = sequence_lengths - 1

        batch_indices = torch.arange(
            batch_size,
            device=logits.device,
        )

        next_token_logits = logits[
            batch_indices,
            prediction_positions,
            :
        ]

        class_logits = next_token_logits.index_select(
            dim=1,
            index=self.label_token_ids,
        )

        predictions = torch.argmax(class_logits, dim=1)

        return {
            "loss": outputs.loss,
            "class_logits": class_logits,
            "predictions": predictions,
        }

    def predict(self, input_ids, attention_mask):
        self.eval()

        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None,
            )

        return outputs["predictions"]


def load_decoder(
    model_name=DEFAULT_MODEL_NAME,
    torch_dtype="auto",
    device_map=None,
):

    tokenizer = load_decoder_tokenizer(model_name)

    model = DecoderClassifier(
        model_name=model_name,
        tokenizer=tokenizer,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )

    return model, tokenizer
