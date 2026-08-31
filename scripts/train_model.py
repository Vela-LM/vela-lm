"""
scripts/train_model.py — Pre-train VelaLM from scratch.

Loads configuration, constructs the model and data pipeline,
and launches the training loop.

Usage:
    python -m scripts.train_model --config configs/v0.1.json
"""

import argparse
import os
import sys

import torch

from data.dataset import build_pretraining_dataloader
from data.encoder import Encoder
from model.lm import VelaLM
from training.config import build_configs, save_config
from training.trainer import Trainer

# TODO: Support multi-GPU launch via torchrun / accelerate
# TODO: Allow individual hyperparameter overrides via CLI flags


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Pre-train VelaLM.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON config file with 'model', 'training' and 'data' sections.",
    )
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from.")
    return parser.parse_args()


def main() -> None:
    """Build the tokenizer, data, model and trainer, then run training."""
    args = parse_args()
    model_cfg, train_cfg, data_cfg = build_configs(args.config)

    if not os.path.isfile(data_cfg.tokenizer_path):
        sys.exit(
            f"Tokenizer artifact not found: {data_cfg.tokenizer_path}\n"
            "Train one first with: python -m scripts.train_tokenizer --corpus <corpus>"
        )

    encoder = Encoder.from_file(data_cfg.tokenizer_path)

    # The embedding table has to match the tokenizer exactly. A stale
    # vocab_size in the config would otherwise surface much later as garbage
    # output or an index error deep in training.
    if model_cfg.vocab_size != encoder.vocab_size:
        print(
            f"[train] config vocab_size={model_cfg.vocab_size} does not match the "
            f"tokenizer ({encoder.vocab_size}); using the tokenizer's value"
        )
        model_cfg.vocab_size = encoder.vocab_size

    if train_cfg.seq_len > model_cfg.max_seq_len:
        sys.exit(
            f"training seq_len={train_cfg.seq_len} exceeds model max_seq_len="
            f"{model_cfg.max_seq_len}"
        )

    print(f"Model config    : {model_cfg}")
    print(f"Training config : {train_cfg}")
    print(f"Data config     : {data_cfg}")

    train_loader = build_pretraining_dataloader(
        data_cfg.train_data_path,
        encoder,
        seq_len=train_cfg.seq_len,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        pin_memory=train_cfg.pin_memory,
        persistent_workers=train_cfg.persistent_workers,
        prefetch_factor=train_cfg.prefetch_factor,
    )

    val_loader = None
    if data_cfg.val_data_path and os.path.exists(data_cfg.val_data_path):
        val_loader = build_pretraining_dataloader(
            data_cfg.val_data_path,
            encoder,
            seq_len=train_cfg.seq_len,
            batch_size=train_cfg.batch_size,
            num_workers=train_cfg.num_workers,
            shuffle=False,
            pin_memory=train_cfg.pin_memory,
            persistent_workers=train_cfg.persistent_workers,
            prefetch_factor=train_cfg.prefetch_factor,
        )
    else:
        print(f"[train] no validation data at {data_cfg.val_data_path}, skipping eval")

    # An epoch-bounded run needs its LR schedule to span the actual run. Left
    # at a config default, lr_decay_steps either floors at min_lr partway
    # through or never decays at all -- neither raises, both quietly waste the
    # run. Same trap that bit finetune.py.
    if train_cfg.num_epochs is not None:
        steps_per_epoch = max(1, len(train_loader) // max(1, train_cfg.gradient_accumulation_steps))
        planned = steps_per_epoch * train_cfg.num_epochs
        if train_cfg.max_steps > planned:
            train_cfg.max_steps = planned
        train_cfg.lr_decay_steps = train_cfg.max_steps
        print(f"[train] {train_cfg.num_epochs} epoch = {train_cfg.max_steps:,} steps; "
              f"LR decays over all of them")

    model = VelaLM(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers,
        n_heads=model_cfg.n_heads,
        d_ff=model_cfg.d_ff,
        max_seq_len=model_cfg.max_seq_len,
        dropout=model_cfg.dropout,
        bias=model_cfg.bias,
        norm_eps=model_cfg.norm_eps,
        tie_weights=model_cfg.tie_weights,
    )
    print(f"Model parameters: {model.num_parameters():,}")

    trainer = Trainer(model, train_loader, train_cfg, val_loader=val_loader)
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Keep the architecture next to the weights so a checkpoint can be rebuilt
    # without guessing which config produced it.
    save_config(model_cfg, os.path.join(train_cfg.checkpoint_dir, "model_config.json"))

    trainer.train()


if __name__ == "__main__":
    main()
