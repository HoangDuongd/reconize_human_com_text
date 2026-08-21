import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from train.model import ConvNet
from train.preprocessing import image_to_tensor


CLASS_NAMES = {0: "Human", 1: "Computer"}


class ClassifyComPer:
    def __init__(self, weight_path, device="auto", target_size=(64, 64)):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.target_size = tuple(target_size)
        self.model = ConvNet().to(self.device)
        self._load_weight(weight_path)
        self.model.eval()

    def _load_weight(self, weight_path) -> None:
        weight_path = Path(weight_path)
        if not weight_path.is_file():
            raise FileNotFoundError(f"Weight does not exist: {weight_path}")
        checkpoint = torch.load(weight_path, map_location=self.device, weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)

    @torch.no_grad()
    def predict_array(self, image_bgr: np.ndarray) -> tuple[str, float]:
        tensor = image_to_tensor(image_bgr, self.target_size).unsqueeze(0).to(self.device)
        probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        class_id = int(probabilities.argmax().item())
        return CLASS_NAMES[class_id], float(probabilities[class_id].item())

    def predict_path(self, image_path) -> tuple[str, float]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return self.predict_array(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Human or Computer text with CNN")
    parser.add_argument("--weight", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    classifier = ClassifyComPer(args.weight, args.device)
    label, confidence = classifier.predict_path(args.image)
    print(f"label={label} confidence={confidence:.4f}")


if __name__ == "__main__":
    main()
