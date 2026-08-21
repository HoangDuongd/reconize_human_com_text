import argparse
from pathlib import Path

import numpy as np

from .dataloader import DataLoader
from .dataset import Dataset
from .logger import Logger
from .logistic import Logistic
from .preprocessing import Preprocessing
from .trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train SIFT-BoVW Logistic classifier")
    parser.add_argument("--train-com", required=True)
    parser.add_argument("--train-per", required=True)
    parser.add_argument("--val-com", required=True)
    parser.add_argument("--val-per", required=True)
    parser.add_argument("--output-dir", default="artifacts/logistic")
    parser.add_argument("--clusters", type=int, default=50)
    parser.add_argument("--target-size", type=int, nargs=2, default=(512, 512), metavar=("H", "W"))
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    return parser.parse_args()


def save_features(path, features, labels, image_paths) -> None:
    np.savez(path, x=features, y=labels, paths=image_paths)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = Preprocessing(args.clusters, args.target_size)
    print("Extracting train SIFT descriptors and fitting KMeans...")
    train_x, train_paths, train_y = preprocessor.fit_transform_pair(
        args.train_com, args.train_per
    )
    print("Transforming validation data with the train KMeans...")
    val_x, val_paths, val_y = preprocessor.transform_pair(args.val_com, args.val_per)
    preprocessor.save(output_dir / "preprocessor.pkl")
    save_features(output_dir / "train_features.npz", train_x, train_y, train_paths)
    save_features(output_dir / "val_features.npz", val_x, val_y, val_paths)

    train_loader = DataLoader(Dataset(train_x, train_y), args.batch_size, shuffle=True)
    val_loader = DataLoader(Dataset(val_x, val_y), args.batch_size, shuffle=False)
    trainer = Trainer(
        train_loader=train_loader,
        val_loader=val_loader,
        model=Logistic(args.clusters),
        logger=Logger(output_dir / "training_log.csv"),
        epochs=args.epochs,
        output_dir=output_dir,
        learning_rate=args.learning_rate,
    )
    print(f"train_samples={len(train_x)} val_samples={len(val_x)} features={args.clusters}")
    trainer.train()


if __name__ == "__main__":
    main()

