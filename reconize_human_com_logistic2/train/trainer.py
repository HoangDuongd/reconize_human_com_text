from pathlib import Path

import numpy as np


class Trainer:
    def __init__(
        self,
        train_loader,
        val_loader,
        model,
        logger,
        epochs,
        output_dir,
        learning_rate=0.05,
    ):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model
        self.logger = logger
        self.epochs = epochs
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.learning_rate = learning_rate

    def train(self) -> None:
        best_accuracy = -1.0
        for epoch in range(1, self.epochs + 1):
            losses = [
                self.model.train_step(features, labels, self.learning_rate)
                for features, labels in self.train_loader
            ]
            train_loss = float(np.mean(losses))
            val_accuracy = self.evaluate()
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                self.model.save(self.output_dir / "best_model.npz")
            self.model.save(self.output_dir / "last_model.npz")
            self.logger.write(
                epoch,
                train_loss,
                val_accuracy,
                str(self.output_dir / "last_model.npz"),
            )
            print(
                f"epoch={epoch}/{self.epochs} "
                f"loss={train_loss:.6f} val_accuracy={val_accuracy:.4%}"
            )

    def evaluate(self) -> float:
        correct = 0
        total = 0
        for features, labels in self.val_loader:
            predictions = self.model.predict_batch(features)
            correct += int((predictions == labels).sum())
            total += len(labels)
        if total == 0:
            raise ValueError("Validation dataset is empty")
        return correct / total

