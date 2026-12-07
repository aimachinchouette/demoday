"""Small CPU-based PyTorch classifier for CEFR research."""

import numpy as np
import torch

from torch import nn

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted


NEURAL_VERSION = "1.0.0"


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        hidden_size=16,
        learning_rate=0.003,
        weight_decay=0.01,
        epochs=100,
        batch_size=32,
        class_weight=None,
        random_state=42,
    ):

        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):

        X = check_array(X, dtype=np.float32)
        y = np.asarray(y)

        if len(X) != len(y):
            raise ValueError("Inconsistent training counts.")

        if y.ndim != 1:
            raise ValueError("Expected one-dimensional labels.")

        if min(
            self.hidden_size,
            self.epochs,
            self.batch_size,
        ) < 1:
            raise ValueError("Invalid training configuration.")

        self.classes_, encoded = np.unique(
            y, return_inverse=True
        )

        self.n_features_in_ = X.shape[1]

        class_count = len(self.classes_)

        if class_count < 2:
            raise ValueError("At least two classes required.")

        counts = np.bincount(encoded)

        if self.class_weight == "balanced":

            weights = len(y) / (class_count * counts)

        elif self.class_weight is None:

            weights = np.ones(class_count)

        else:

            raise ValueError("Unknown class weighting.")

        self.class_weights_ = {
            str(label): float(weight)
            for label, weight in zip(
                self.classes_, weights
            )
        }

        features = torch.tensor(
            X, dtype=torch.float32, device="cpu"
        )

        targets = torch.tensor(
            encoded, dtype=torch.long, device="cpu"
        )

        class_weights = torch.tensor(
            weights, dtype=torch.float32, device="cpu"
        )

        previous_threads = torch.get_num_threads()

        try:

            torch.set_num_threads(1)

            with torch.random.fork_rng(devices=[]):

                torch.manual_seed(self.random_state)

                generator = torch.Generator(device="cpu")
                generator.manual_seed(self.random_state)

                self.network_ = nn.Sequential(
                    nn.Linear(
                        self.n_features_in_,
                        self.hidden_size,
                    ),
                    nn.ReLU(),
                    nn.Linear(
                        self.hidden_size,
                        class_count,
                    ),
                ).cpu()

                optimizer = torch.optim.AdamW(
                    self.network_.parameters(),
                    lr=self.learning_rate,
                    weight_decay=self.weight_decay,
                )

                criterion = nn.CrossEntropyLoss(
                    weight=class_weights,
                    reduction="none",
                )

                self.loss_history_ = []

                def training_loss():

                    with torch.no_grad():

                        logits = self.network_(features)

                        loss = criterion(
                            logits, targets
                        ).mean()

                    value = float(loss.item())

                    if not np.isfinite(value):
                        raise RuntimeError(
                            "Non-finite training loss."
                        )

                    return value

                self.loss_history_.append(
                    training_loss()
                )

                for epoch in range(self.epochs):

                    self.network_.train()

                    order = torch.randperm(
                        len(features),
                        generator=generator,
                    )

                    for start in range(
                        0, len(features), self.batch_size
                    ):

                        indices = order[
                            start:start + self.batch_size
                        ]

                        x_batch = features[indices]
                        y_batch = targets[indices]

                        # Forward propagation.
                        logits = self.network_(x_batch)

                        # Weighted cross-entropy.
                        loss = criterion(
                            logits, y_batch
                        ).mean()

                        if not torch.isfinite(loss):
                            raise RuntimeError(
                                "Non-finite batch loss."
                            )

                        # Reset accumulated gradients.
                        optimizer.zero_grad(set_to_none=True)

                        # Backpropagation.
                        loss.backward()

                        # Update model parameters.
                        optimizer.step()

                    self.loss_history_.append(
                        training_loss()
                    )

                self.network_.eval()

        finally:

            torch.set_num_threads(previous_threads)

        self.n_iter_ = self.epochs

        self.parameter_count_ = sum(
            parameter.numel()
            for parameter in self.network_.parameters()
            if parameter.requires_grad
        )

        return self

    def predict_proba(self, X):

        check_is_fitted(
            self, ["network_", "classes_"]
        )

        X = check_array(X, dtype=np.float32)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count mismatch.")

        features = torch.tensor(
            X, dtype=torch.float32, device="cpu"
        )

        self.network_.eval()

        with torch.no_grad():

            logits = self.network_(features)

            probabilities = torch.softmax(
                logits, dim=1
            ).numpy()

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                "Non-finite model probabilities."
            )

        return probabilities

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return self.classes_[
            probabilities.argmax(axis=1)
        ]
