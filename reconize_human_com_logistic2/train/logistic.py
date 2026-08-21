from pathlib import Path

import numpy as np


class Logistic:
    """Binary logistic regression optimized with Adam."""

    def __init__(self, data_dimension: int):
        self.weights = np.zeros(data_dimension + 1, dtype=np.float64)
        self.first_moment = np.zeros_like(self.weights)
        self.second_moment = np.zeros_like(self.weights)
        self.step = 0

    @staticmethod
    def sigmoid(logit):
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500)))

    def train_step(
        self,
        features,
        labels,
        learning_rate=0.05,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ) -> float:
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        if len(features) == 0:
            raise ValueError("Cannot train with an empty batch")
        features_with_bias = np.column_stack((features, np.ones(len(features))))
        logits = features_with_bias @ self.weights
        probabilities = self.sigmoid(logits)
        clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
        loss = -np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))
        gradient = features_with_bias.T @ (probabilities - labels) / len(features)

        self.step += 1
        self.first_moment = beta1 * self.first_moment + (1.0 - beta1) * gradient
        self.second_moment = beta2 * self.second_moment + (1.0 - beta2) * gradient**2
        first_hat = self.first_moment / (1.0 - beta1**self.step)
        second_hat = self.second_moment / (1.0 - beta2**self.step)
        self.weights -= learning_rate * first_hat / (np.sqrt(second_hat) + epsilon)
        return float(loss)

    def predict_proba_batch(self, features) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        features_with_bias = np.column_stack((features, np.ones(len(features))))
        return self.sigmoid(features_with_bias @ self.weights)

    def predict_batch(self, features) -> np.ndarray:
        return (self.predict_proba_batch(features) >= 0.5).astype(np.int64)

    def predict_proba(self, observation) -> float:
        return float(self.predict_proba_batch(np.asarray(observation)[None, :])[0])

    def predict(self, observation) -> int:
        return int(self.predict_proba(observation) >= 0.5)

    def get_weights(self) -> np.ndarray:
        return self.weights.copy()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, weights=self.weights)

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path) as data:
            weights = np.asarray(data["weights"], dtype=np.float64)
        model = cls(len(weights) - 1)
        model.weights = weights
        return model

