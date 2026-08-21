import pickle
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.utils import shuffle


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class Preprocessing:
    def __init__(self, n_clusters=50, target_size=(512, 512), random_state=42, kmeans=None):
        self.n_clusters = kmeans.n_clusters if kmeans is not None else n_clusters
        self.target_size = tuple(target_size)
        self.random_state = random_state
        self.kmeans = kmeans
        self.sift = cv2.SIFT_create()

    @staticmethod
    def list_images(directory: str | Path) -> list[Path]:
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
        return sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def resize_padding(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")
        target_h, target_w = self.target_size
        height, width = image.shape[:2]
        scale = min(target_h / height, target_w / width)
        new_h = max(1, int(round(height * scale)))
        new_w = max(1, int(round(width * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        canvas = np.full((target_h, target_w, 3), 255, dtype=image.dtype)
        top = (target_h - new_h) // 2
        left = (target_w - new_w) // 2
        canvas[top:top + new_h, left:left + new_w] = resized
        return canvas

    def extract_descriptor(self, image: np.ndarray):
        gray = cv2.cvtColor(self.resize_padding(image), cv2.COLOR_BGR2GRAY)
        _, descriptor = self.sift.detectAndCompute(gray, None)
        return descriptor

    def _read_descriptors(self, paths, labels=None):
        valid_paths = []
        valid_labels = []
        descriptors = []
        for index, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                print(f"skip unreadable image: {path}")
                continue
            descriptor = self.extract_descriptor(image)
            if descriptor is None or len(descriptor) == 0:
                print(f"skip image without SIFT descriptor: {path}")
                continue
            valid_paths.append(str(path))
            descriptors.append(np.asarray(descriptor, dtype=np.float32))
            if labels is not None:
                valid_labels.append(labels[index])
        if not descriptors:
            raise ValueError("No SIFT descriptors could be extracted")
        labels_array = None if labels is None else np.asarray(valid_labels, dtype=np.int64)
        return descriptors, np.asarray(valid_paths), labels_array

    def fit(self, paths) -> None:
        descriptors, _, _ = self._read_descriptors(paths)
        all_descriptors = np.vstack(descriptors)
        if len(all_descriptors) < self.n_clusters:
            raise ValueError(
                f"Need at least {self.n_clusters} descriptors, got {len(all_descriptors)}"
            )
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        self.kmeans.fit(all_descriptors)

    def descriptors_to_bovw(self, descriptors) -> np.ndarray:
        if self.kmeans is None:
            raise RuntimeError("KMeans is not fitted")
        features = np.zeros((len(descriptors), self.n_clusters), dtype=np.float64)
        for index, descriptor in enumerate(descriptors):
            words = self.kmeans.predict(descriptor)
            features[index] = np.bincount(words, minlength=self.n_clusters)
        return normalize(features, norm="l1", axis=1)

    def transform(self, paths, labels=None):
        descriptors, valid_paths, valid_labels = self._read_descriptors(paths, labels)
        return self.descriptors_to_bovw(descriptors), valid_paths, valid_labels

    def fit_transform_pair(self, data_com, data_per):
        computer_paths = self.list_images(data_com)
        human_paths = self.list_images(data_per)
        paths = np.asarray(computer_paths + human_paths, dtype=object)
        labels = np.asarray([1] * len(computer_paths) + [0] * len(human_paths))
        paths, labels = shuffle(paths, labels, random_state=self.random_state)
        descriptors, valid_paths, valid_labels = self._read_descriptors(paths, labels)
        all_descriptors = np.vstack(descriptors)
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        ).fit(all_descriptors)
        return self.descriptors_to_bovw(descriptors), valid_paths, valid_labels

    def transform_pair(self, data_com, data_per):
        computer_paths = self.list_images(data_com)
        human_paths = self.list_images(data_per)
        paths = np.asarray(computer_paths + human_paths, dtype=object)
        labels = np.asarray([1] * len(computer_paths) + [0] * len(human_paths))
        return self.transform(paths, labels)

    def transform_image(self, image: np.ndarray) -> np.ndarray:
        descriptor = self.extract_descriptor(image)
        if descriptor is None or len(descriptor) == 0:
            raise ValueError("Image has no SIFT descriptor")
        return self.descriptors_to_bovw([descriptor])[0]

    def save(self, path: str | Path) -> None:
        if self.kmeans is None:
            raise RuntimeError("Cannot save an unfitted preprocessor")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(
                {
                    "kmeans": self.kmeans,
                    "target_size": self.target_size,
                    "random_state": self.random_state,
                },
                file,
            )

    @classmethod
    def load(cls, path: str | Path):
        with Path(path).open("rb") as file:
            state = pickle.load(file)
        return cls(
            target_size=state["target_size"],
            random_state=state["random_state"],
            kmeans=state["kmeans"],
        )

