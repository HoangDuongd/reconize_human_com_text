import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .logger import Logger
from .model import ConvNet
from .preprocessing import ImageDataset
from .training_loop import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train the CNN text classifier")
    parser.add_argument("--train-com", required=True)
    parser.add_argument("--train-per", required=True)
    parser.add_argument("--val-com", required=True)
    parser.add_argument("--val-per", required=True)
    parser.add_argument("--output-dir", default="artifacts/torch")
    parser.add_argument("--target-size", type=int, nargs=2, default=(64, 64), metavar=("H", "W"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = ImageDataset(args.train_com, args.train_per, args.target_size)
    val_dataset = ImageDataset(args.val_com, args.val_per, args.target_size)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    model = ConvNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    trainer = Trainer(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        loss_function=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        epochs=args.epochs,
        logger=Logger(output_dir / "training_log.csv"),
        output_dir=output_dir,
        device=device,
    )
    print(f"device={device} train_samples={len(train_dataset)} val_samples={len(val_dataset)}")
    trainer.train()


if __name__ == "__main__":
    main()

