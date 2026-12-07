import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from labels import LABELS, LABEL_TO_ID
from ..base import BaseModel


class _TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length, labels=None):
        self.texts = [str(text) for text in texts]
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels = None if labels is None else [LABEL_TO_ID[label] for label in labels]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


class _MiniLMClassifier(nn.Module):
    def __init__(self, encoder, hidden_size: int, num_labels: int):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        encoder_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_inputs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**encoder_inputs)
        token_embeddings = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
        pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.classifier(self.dropout(pooled))


class MiniLMTorch(BaseModel):
    """Classifieur CEFR MiniLM entraîné avec PyTorch."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 8,
        max_length: int = 256,
        epochs: int = 3,
        learning_rate: float = 2e-5,
        seed: int = 42,
    ):
        self.params = {
            "model_name": model_name,
            "batch_size": batch_size,
            "max_length": max_length,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "seed": seed,
        }
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"MiniLM utilise le périphérique : {self.device}")
        self.tokenizer = None
        self.model = None

    def _initialize(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.params["model_name"])
        encoder = AutoModel.from_pretrained(self.params["model_name"])
        hidden_size = encoder.config.hidden_size
        self.model = _MiniLMClassifier(encoder, hidden_size, len(LABELS)).to(self.device)

    def _loader(self, texts, labels=None, shuffle=False):
        dataset = _TextDataset(
            texts,
            self.tokenizer,
            self.params["max_length"],
            labels=labels,
        )
        return DataLoader(
            dataset,
            batch_size=self.params["batch_size"],
            shuffle=shuffle,
        )

    def fit(self, texts: list[str], labels: list[str]) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts et labels doivent avoir la même longueur.")
        if not texts:
            raise ValueError("Le jeu d'entraînement est vide.")

        seed = self.params["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self._initialize()
        train_loader = self._loader(texts, labels=labels, shuffle=True)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.params["learning_rate"],
        )
        loss_function = nn.CrossEntropyLoss()

        for epoch in range(self.params["epochs"]):
            self.model.train()
            total_loss = 0.0

            for batch in train_loader:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                target_labels = batch.pop("labels")
                optimizer.zero_grad()
                logits = self.model(**batch)
                loss = loss_function(logits, target_labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            average_loss = total_loss / len(train_loader)
            print(
                f"Époque {epoch + 1}/{self.params['epochs']} "
                f"- perte : {average_loss:.4f}"
            )

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Le modèle MiniLM n'est pas entraîné ou chargé.")
        if not texts:
            return []

        self.model.eval()
        probabilities = []
        loader = self._loader(texts)

        with torch.no_grad():
            for batch in loader:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                logits = self.model(**batch)
                batch_probabilities = torch.softmax(logits, dim=1)
                probabilities.extend(batch_probabilities.cpu().tolist())

        return probabilities

    def predict(self, texts: list[str]) -> list[str]:
        probabilities = self.predict_proba(texts)
        return [
            LABELS[max(range(len(row)), key=row.__getitem__)]
            for row in probabilities
        ]

    def save(self, output_dir: Path) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Impossible de sauvegarder un modèle non entraîné.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(output_dir / "tokenizer")
        self.model.encoder.save_pretrained(output_dir / "encoder")
        torch.save(
            self.model.classifier.state_dict(),
            output_dir / "classifier.pt",
        )
        (output_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "params": self.params,
                    "hidden_size": self.model.classifier.in_features,
                    "labels": list(LABELS),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, model_dir: Path) -> "MiniLMTorch":
        model_dir = Path(model_dir)
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        instance = cls(**metadata["params"])
        instance.tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
        encoder = AutoModel.from_pretrained(model_dir / "encoder")
        instance.model = _MiniLMClassifier(
            encoder,
            metadata["hidden_size"],
            len(LABELS),
        ).to(instance.device)
        classifier_state = torch.load(
            model_dir / "classifier.pt",
            map_location=instance.device,
            weights_only=True,
        )
        instance.model.classifier.load_state_dict(classifier_state)
        instance.model.eval()
        return instance
