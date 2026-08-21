import numpy as np


class Dataset:
    def __init__(self, observations, labels):
        self.observations = np.asarray(observations, dtype=np.float64)
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.observations) != len(self.labels):
            raise ValueError("Observations and labels must have the same length")

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, index: int):
        return self.observations[index], self.labels[index]

