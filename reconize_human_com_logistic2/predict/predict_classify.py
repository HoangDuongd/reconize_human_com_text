import argparse

import cv2

from train.logistic import Logistic
from train.preprocessing import Preprocessing


class ClassifyComPer:
    def __init__(self, preprocessor_path, model_path):
        self.preprocessor = Preprocessing.load(preprocessor_path)
        self.model = Logistic.load(model_path)

    def predict_array(self, image_bgr):
        feature = self.preprocessor.transform_image(image_bgr)
        probability_computer = self.model.predict_proba(feature)
        if probability_computer >= 0.5:
            return "Computer", probability_computer
        return "Human", 1.0 - probability_computer

    def predict_path(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return self.predict_array(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict with SIFT-BoVW Logistic classifier")
    parser.add_argument("--preprocessor", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    classifier = ClassifyComPer(args.preprocessor, args.model)
    label, confidence = classifier.predict_path(args.image)
    print(f"label={label} confidence={confidence:.4f}")


if __name__ == "__main__":
    main()
