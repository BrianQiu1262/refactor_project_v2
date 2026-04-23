
import numpy as np
from torch.utils.data import Dataset, Subset


def get_random_test_parts(num_parts=100, test_size=10, seed=42):
    np.random.seed(seed)
    parts = np.arange(1, num_parts + 1)
    test_parts = np.random.choice(parts, test_size, replace=False).tolist()
    return sorted(test_parts)


def split_dataset_parts(num_parts, dataset: Dataset, test_parts: list, exclude_parts: list | None = None):
    exclude_parts = exclude_parts or []
    if not isinstance(dataset, Dataset):
        raise ValueError("数据集应为 torch.utils.data.Dataset 的实例")

    total_size = len(dataset)
    fold_size = total_size // num_parts
    remainder = total_size % num_parts

    indices = list(range(total_size))
    train_indices = []
    test_indices = []

    for i in range(num_parts):
        part_id = i + 1
        if part_id in exclude_parts:
            continue
        start = i * fold_size + min(i, remainder)
        end = start + fold_size + (1 if i < remainder else 0)

        if part_id in test_parts:
            test_indices.extend(indices[start:end])
        else:
            train_indices.extend(indices[start:end])

    return Subset(dataset, train_indices), Subset(dataset, test_indices)
