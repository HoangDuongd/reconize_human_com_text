from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def resize_with_white_padding(
    image_bgr: np.ndarray,
    target_size: tuple[int, int] = (64, 64),
) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty")

    target_h, target_w = target_size
    height, width = image_bgr.shape[:2]
    scale = min(target_h / height, target_w / width)
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((target_h, target_w, 3), 255, dtype=image_bgr.dtype)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def image_to_tensor(image_bgr: np.ndarray, target_size: tuple[int, int]) -> torch.Tensor:
    canvas = resize_with_white_padding(image_bgr, target_size)
    image_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image_rgb).permute(2, 0, 1).contiguous().float().div(255.0)


class ImageDataset(Dataset):
    def __init__(self, data_com: str | Path, data_per: str | Path, target_size=(64, 64)):
        computer_images = list_images(data_com)
        human_images = list_images(data_per)
        self.samples = [(path, 1) for path in computer_images]
        self.samples.extend((path, 0) for path in human_images)
        if not self.samples:
            raise ValueError("No supported images were found in the dataset")
        self.target_size = tuple(target_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        tensor = image_to_tensor(image, self.target_size)
        return tensor, torch.tensor(label, dtype=torch.long), str(path)

