
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.datasets import NmfFusionDatasetConfig, build_nmf_fusion_dataset
from data.splits import get_random_test_parts, split_dataset_parts
from engine.trainer import Trainer
from lvmodel.fusion.nmf_dual_stream_fusion import FusionBranchConfig, ITransformerConfig, NmfDualStreamFusionModel


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(Path(args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else torch.device(cfg["device"])
    set_seed(cfg["seed"])

    dataset_cfg = NmfFusionDatasetConfig(
        file_paths=cfg["data"]["file_paths"],
        window_size=cfg["data"]["window_size"],
        hop_size=cfg["data"]["hop_size"],
        nmf_rank=cfg["data"]["nmf_rank"],
    )
    dataset = build_nmf_fusion_dataset(dataset_cfg, device=device)

    test_parts = get_random_test_parts(
        num_parts=cfg["data"]["num_splits"],
        test_size=cfg["data"]["test_size"],
        seed=cfg["data"]["split_seed"],
    )
    train_set, test_set = split_dataset_parts(cfg["data"]["num_splits"], dataset, test_parts)

    train_loader = DataLoader(train_set, batch_size=cfg["data"]["batch_size"], shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

    itr_cfg = ITransformerConfig(**cfg["model"]["itransformer"])
    model_cfg = FusionBranchConfig(
        input_feature1=cfg["model"]["input_feature1"],
        input_feature2=cfg["model"]["input_feature2"],
        kernel_size1=cfg["model"]["kernel_size1"],
        kernel_size2=cfg["model"]["kernel_size2"],
        output_features=cfg["model"]["output_features"],
        dropout_prob=cfg["model"]["dropout_prob"],
        cnnout=cfg["model"]["cnnout"],
        itransformer=itr_cfg,
    )

    model = NmfDualStreamFusionModel(model_cfg).to(device)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    criterion = torch.nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    trainer = Trainer(model, optimizer, criterion, device)

    best_loss = float("inf")
    patience = cfg["train"]["early_stop_patience"]
    no_improve = 0

    for epoch in range(cfg["train"]["epochs"]):
        train_loss = trainer.train_one_epoch(train_loader)
        val_loss = trainer.evaluate(test_loader)
        print(f"Epoch [{epoch + 1}/{cfg['train']['epochs']}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        if val_loss < best_loss:
            best_loss = val_loss
            no_improve = 0
            save_path = Path("experiments") / "best_model.pt"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break


if __name__ == "__main__":
    main()
