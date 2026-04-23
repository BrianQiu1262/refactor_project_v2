
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TrainerConfig:
    epochs: int = 30
    lr: float = 1e-3
    early_stop_patience: int = 10
    val_interval: int = 1


class Trainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, criterion, device: torch.device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def train_one_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for nmf_h_t, nmf_w, raw_emg, targets in train_loader:
            nmf_h_t = nmf_h_t.to(self.device)
            nmf_w = nmf_w.to(self.device)
            raw_emg = raw_emg.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(nmf_h_t, nmf_w, raw_emg)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * targets.size(0)
            total_samples += targets.size(0)

        return total_loss / max(total_samples, 1)

    @torch.no_grad()
    def evaluate(self, data_loader):
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        for nmf_h_t, nmf_w, raw_emg, targets in data_loader:
            nmf_h_t = nmf_h_t.to(self.device)
            nmf_w = nmf_w.to(self.device)
            raw_emg = raw_emg.to(self.device)
            targets = targets.to(self.device)

            outputs = self.model(nmf_h_t, nmf_w, raw_emg)
            loss = self.criterion(outputs, targets)
            total_loss += loss.item() * targets.size(0)
            total_samples += targets.size(0)

        return total_loss / max(total_samples, 1)
