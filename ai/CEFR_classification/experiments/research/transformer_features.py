"""Frozen pretrained transformer representations for CEFR research."""

import json
import re

from pathlib import Path

import numpy as np
import torch

from transformers import AutoModel, AutoTokenizer


TRANSFORMER_VERSION = "1.0.0"

MODEL_ID = "distilbert/distilbert-base-uncased"

EMBEDDING_DIMENSION = 768

DEFAULT_MAX_LENGTH = 256
DEFAULT_BATCH_SIZE = 32


def mean_pooling(hidden_states, attention_mask):
    """Average contextual token representations, excluding padding."""

    if hidden_states.ndim != 3:
        raise ValueError("Invalid hidden-state dimensions.")

    if attention_mask.shape != hidden_states.shape[:2]:
        raise ValueError("Attention-mask shape mismatch.")

    if not torch.all(
        (attention_mask == 0) | (attention_mask == 1)
    ):
        raise ValueError("Invalid attention-mask values.")

    mask = attention_mask.unsqueeze(-1).to(
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    counts = mask.sum(dim=1)

    if torch.any(counts == 0):
        raise ValueError("Empty attention mask.")

    pooled = (
        hidden_states * mask
    ).sum(dim=1) / counts

    return pooled


def resolve_device(device):

    if device not in {"cpu", "cuda"}:
        raise ValueError("Expected cpu or cuda device.")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    return torch.device(device)


def validate_configuration(max_length, batch_size):

    if type(max_length) is not int:
        raise ValueError("Invalid maximum sequence length.")

    if not 2 <= max_length <= 512:
        raise ValueError("Maximum length must be between 2 and 512.")

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Invalid batch size.")


def load_model_provenance(model_dir):

    model_dir = Path(model_dir)

    provenance = json.loads(
        (model_dir / "provenance.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        provenance.get("model_id") != MODEL_ID
        or provenance.get("checkpoint_type") != "pretrained_base"
        or provenance.get("previous_lingorank_weights") is not False
        or provenance.get("revision") != model_dir.name
        or not re.fullmatch(
            r"[0-9a-f]{40}",
            provenance.get("revision", ""),
        )
    ):
        raise RuntimeError("Unexpected pretrained model provenance.")

    if provenance.get("licence") != "apache-2.0":
        raise RuntimeError("Unexpected model licence.")

    return provenance


class FrozenTransformerEncoder:

    def __init__(
        self,
        model_dir,
        *,
        device="cuda",
        max_length=DEFAULT_MAX_LENGTH,
        batch_size=DEFAULT_BATCH_SIZE,
    ):

        validate_configuration(max_length, batch_size)

        self.model_dir = Path(model_dir)
        self.device = resolve_device(device)

        self.max_length = max_length
        self.batch_size = batch_size

        self.provenance = load_model_provenance(
            self.model_dir
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            local_files_only=True,
            trust_remote_code=False,
        )

        self.model = AutoModel.from_pretrained(
            self.model_dir,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )

        if self.model.config.model_type != "distilbert":
            raise RuntimeError("Unexpected transformer architecture.")

        self.embedding_dimension = self.model.config.hidden_size

        if self.embedding_dimension != EMBEDDING_DIMENSION:
            raise RuntimeError("Unexpected embedding dimension.")

        if (
            self.max_length
            > self.model.config.max_position_embeddings
        ):
            raise ValueError("Maximum length exceeds model capacity.")

        self.model.requires_grad_(False)

        self.model = self.model.to(
            device=self.device,
            dtype=torch.float32,
        )

        self.model.eval()

    @property
    def parameter_count(self):

        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

    @property
    def trainable_parameter_count(self):

        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

    def configuration(self):

        return {
            "transformer_version": TRANSFORMER_VERSION,
            "model_id": self.provenance["model_id"],
            "model_revision": self.provenance["revision"],
            "model_licence": self.provenance["licence"],
            "embedding_dimension": self.embedding_dimension,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "device": str(self.device),
            "precision": "float32",
            "pooling": "attention_mask_mean",
            "padding": "dynamic",
            "truncation": True,
            "special_tokens": True,
            "pooling_includes_special_tokens": True,
            "encoder_frozen": True,
            "encoder_parameters": self.parameter_count,
            "encoder_trainable_parameters":
                self.trainable_parameter_count,
        }

    def encode(self, texts):

        if isinstance(texts, str):
            raise ValueError("Expected a sequence of texts.")

        texts = list(texts)

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError("Invalid input text.")

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32,
            )

        self.model.eval()

        batches = []

        with torch.inference_mode():

            for start in range(
                0, len(texts), self.batch_size
            ):

                batch = texts[
                    start:start + self.batch_size
                ]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    add_special_tokens=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                )

                inputs = {
                    name: tensor.to(self.device)
                    for name, tensor in inputs.items()
                }

                outputs = self.model(**inputs)

                embeddings = mean_pooling(
                    outputs.last_hidden_state,
                    inputs["attention_mask"],
                )

                batches.append(
                    embeddings.cpu().numpy()
                )

        result = np.concatenate(batches, axis=0)

        if result.shape != (
            len(texts), self.embedding_dimension
        ):
            raise RuntimeError("Unexpected embedding shape.")

        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite transformer embeddings.")

        return result
