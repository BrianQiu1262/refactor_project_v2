
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from data.windowing import generate_nmf_sliding_windows


@dataclass
class NmfFusionDatasetConfig:
    file_paths: list[str]
    window_size: int
    hop_size: int
    nmf_rank: int


def build_nmf_fusion_dataset(config: NmfFusionDatasetConfig, device='cpu'):
    all_h_t = []
    all_w = []
    all_targets = []
    all_emg = []

    for file_path in config.file_paths:
        df = pd.read_csv(Path(file_path))
        arr = df.values
        result = generate_nmf_sliding_windows(arr, config.window_size, config.hop_size, config.nmf_rank)
        all_h_t.append(result["nmf_h_t"])
        all_w.append(result["nmf_w"])
        all_targets.append(result["targets"])
        all_emg.append(result["raw_emg"])

    nmf_h_t = np.concatenate(all_h_t, axis=0)
    nmf_w = np.concatenate(all_w, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    raw_emg = np.concatenate(all_emg, axis=0)

    tensor_h_t = torch.tensor(nmf_h_t.astype(np.float32)).to(device)
    tensor_w = torch.tensor(nmf_w.astype(np.float32)).to(device)
    tensor_targets = torch.tensor(targets.astype(np.float32)).to(device)
    tensor_emg = torch.tensor(raw_emg.astype(np.float32)).to(device)

    return TensorDataset(tensor_h_t, tensor_w, tensor_emg, tensor_targets)
