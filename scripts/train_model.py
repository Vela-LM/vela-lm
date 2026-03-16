"""
scripts/train_model.py — Pre-train VelaLM from scratch.

Loads configuration, constructs the model and data pipeline,
and launches the training loop.

Usage:
    python scripts/train_model.py --config configs/pretrain_small.json
"""

import argparse
import torch

from model.lm import VelaLM
from training.config import ModelConfig, TrainingConfig, DataConfig, load_config
from training.trainer import Trainer
from data.dataset import build_pretraining_dataloader

# TODO: Set random seed for reproducibility
# TODO: Initialize W&B run if wandb_project is set in config
# TODO: Support multi-GPU launch via torchrun / accelerate


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Pre-train VelaLM.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON config file. Overrides all defaults.",
    )
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from.")
    # TODO: Allow individual hyperparameter overrides via CLI flags
    return parser.parse_args()


def main() -> None:
    """
    Main training entry point.

    TODO: Load and merge config from file + CLI overrides.
    TODO: Build model, dataloader, and trainer; call trainer.train().
    """
    args = parse_args()

    # Load configs (use defaults if no config file provided)
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    data_cfg = DataConfig()

    if args.config:
        overrides = load_config(args.config)
        # TODO: Apply overrides to config dataclasses

    print("Model config :", model_cfg)
    print("Training config:", train_cfg)
    print("Data config  :", data_cfg)

    # TODO: Instantiate tokenizer
    tokenizer = None  # TODO: Load from data_cfg.tokenizer_path

    # TODO: Build dataloaders
    # train_loader = build_pretraining_dataloader(...)
    train_loader = None  # TODO: Remove once implemented

    # Build model
    model = VelaLM(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers,
        n_heads=model_cfg.n_heads,
        d_ff=model_cfg.d_ff,
        max_seq_len=model_cfg.max_seq_len,
        dropout=model_cfg.dropout,
        bias=model_cfg.bias,
    )
    print(f"Model parameters: {model.num_parameters():,}")

    # TODO: Initialize Trainer and call trainer.train()
    raise NotImplementedError("Training script not yet fully wired up")


if __name__ == "__main__":
    main()
