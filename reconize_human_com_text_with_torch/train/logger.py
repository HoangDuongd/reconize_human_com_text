import csv
from datetime import datetime
from pathlib import Path


class Logger:
    def __init__(self, log_file: str | Path):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_file.exists():
            with self.log_file.open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(
                    ["timestamp", "epoch", "train_loss", "val_accuracy", "checkpoint"]
                )

    def write(self, epoch: int, loss: float, accuracy: float, checkpoint: str) -> None:
        with self.log_file.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [datetime.now().isoformat(timespec="seconds"), epoch, loss, accuracy, checkpoint]
            )

