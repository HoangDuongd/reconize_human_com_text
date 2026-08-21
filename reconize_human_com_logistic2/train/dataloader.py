import numpy as np


class DataLoader:
    def __init__(self, dataset, batch_size=32, shuffle=True, drop_last=False, seed=42):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            self.rng.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]
            if self.drop_last and len(batch_indices) < self.batch_size:
                break
            samples = [self.dataset[index] for index in batch_indices]
            features, labels = zip(*samples)
            yield np.asarray(features), np.asarray(labels)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return int(np.ceil(len(self.dataset) / self.batch_size))

