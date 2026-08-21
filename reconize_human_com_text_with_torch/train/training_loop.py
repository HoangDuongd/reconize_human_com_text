from pathlib import Path

import torch


class Trainer:
    def __init__(
        self,
        train_loader,
        val_loader,
        model,
        loss_function,
        optimizer,
        epochs: int,
        logger,
        output_dir: str | Path,
        device: torch.device,
    ):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model.to(device)
        self.loss_function = loss_function
        self.optimizer = optimizer
        self.epochs = epochs
        self.logger = logger
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

    def train(self) -> None:
        best_accuracy = -1.0
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_one_epoch()
            val_accuracy = self.evaluate()
            checkpoint = self.checkpoint_dir / f"epoch_{epoch:03d}.pth"
            self.save_checkpoint(checkpoint, epoch, val_accuracy)
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                self.save_checkpoint(self.output_dir / "best.pth", epoch, val_accuracy)
            self.logger.write(epoch, train_loss, val_accuracy, str(checkpoint))
            print(
                f"epoch={epoch}/{self.epochs} "
                f"loss={train_loss:.6f} val_accuracy={val_accuracy:.4%}"
            )

    def train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        for images, labels, _ in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            logits = self.model(images)
            loss = self.loss_function(logits, labels)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
        return total_loss / total_samples

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        correct = 0
        total = 0
        for images, labels, _ in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            predictions = self.model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
        if total == 0:
            raise ValueError("Validation dataset is empty")
        return correct / total

    def save_checkpoint(self, path: Path, epoch: int, accuracy: float) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "epoch": epoch,
                "val_accuracy": accuracy,
            },
            path,
        )

