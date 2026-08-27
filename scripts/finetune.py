"""
scripts/finetune.py — Supervised fine-tuning (SFT) of VelaLM.

Loads a pre-trained checkpoint and fine-tunes on instruction-response pairs.

Usage:
    python -m scripts.finetune \
        --checkpoint checkpoints/v0.1-vi/final.pt \
        --sft-data data/sft-vi/sft_train.jsonl \
        --val-data data/sft-vi/sft_val.jsonl
"""

import argparse
import json
import os
import sys

import torch

from data.encoder import Encoder
from data.sft_dataset import build_sft_dataloader
from model.lm import VelaLM
from training.config import ModelConfig, TrainingConfig, apply_overrides, build_configs
from training.trainer import Trainer

# TODO: Add LoRA / PEFT support for parameter-efficient fine-tuning
# TODO: Implement DPO (Direct Preference Optimization) as an alternative to SFT


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Supervised fine-tune VelaLM.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Pre-trained checkpoint to fine-tune from.")
    parser.add_argument("--config", type=str, default=None,
                        help="JSON config; defaults come from the checkpoint's model_config.json.")
    parser.add_argument("--sft-data", type=str, default="data/sft-vi/sft_train.jsonl",
                        help="Path to the SFT training JSONL file.")
    parser.add_argument("--val-data", type=str, default=None,
                        help="Optional path to an SFT validation JSONL file.")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/artifacts/vocab-vi.json",
                        help="Tokenizer artifact.")
    parser.add_argument("--output-dir", type=str, default="checkpoints/sft-vi",
                        help="Directory to save fine-tuned checkpoints.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of fine-tuning epochs.")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="Learning rate; well below pre-training, to avoid erasing it.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=None,
                        help="Defaults to the checkpoint's max_seq_len.")
    return parser.parse_args()


def infer_tie_weights(state: dict) -> bool:
    """
    Work out whether a checkpoint was trained with tied weights.

    Args:
        state: The checkpoint's model state_dict.

    Returns:
        True if the embedding and LM head hold the same values.

    Checkpoints written before tie_weights existed have no record of it, so
    their sidecar config silently picks up today's default. Reading it off the
    weights themselves cannot go stale.
    """
    head, emb = state.get("lm_head.weight"), state.get("token_emb.weight")
    if head is None or emb is None or head.shape != emb.shape:
        return False
    return torch.equal(head, emb)


def load_model_config(checkpoint: str, config_path: str, state: dict) -> ModelConfig:
    """
    Rebuild the architecture the checkpoint was trained with.

    Args:
        checkpoint: Path to the checkpoint file.
        config_path: Optional explicit config file.
        state: The checkpoint's model state_dict, used to settle tie_weights.

    Returns:
        A ModelConfig matching the checkpoint.
    """
    if config_path:
        cfg = build_configs(config_path)[0]
    else:
        # save_config writes this next to every checkpoint precisely so the
        # architecture does not have to be guessed here.
        sidecar = os.path.join(os.path.dirname(checkpoint), "model_config.json")
        if not os.path.isfile(sidecar):
            sys.exit(f"No model_config.json beside {checkpoint}; pass --config.")
        with open(sidecar, encoding="utf-8") as f:
            cfg = apply_overrides(ModelConfig(), json.load(f))

    tied = infer_tie_weights(state)
    if tied != cfg.tie_weights:
        print(f"[finetune] checkpoint has tie_weights={tied}; using that")
        cfg.tie_weights = tied
    return cfg


def main() -> None:
    """Load the pre-trained model, then fine-tune it on instruction pairs."""
    args = parse_args()

    if not os.path.isfile(args.checkpoint):
        sys.exit(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.isfile(args.tokenizer):
        sys.exit(f"Tokenizer not found: {args.tokenizer}")

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"]
    model_cfg = load_model_config(args.checkpoint, args.config, state)
    del state

    encoder = Encoder.from_file(args.tokenizer)

    if model_cfg.vocab_size != encoder.vocab_size:
        sys.exit(
            f"Checkpoint vocab_size={model_cfg.vocab_size} does not match the tokenizer "
            f"({encoder.vocab_size}). Fine-tuning needs the tokenizer it was pre-trained with."
        )

    seq_len = args.seq_len or model_cfg.max_seq_len
    train_cfg = TrainingConfig(
        learning_rate=args.lr,
        min_lr=args.lr / 10,
        # Short warmup: the model is already trained, this only eases the
        # optimizer in rather than reshaping the representation.
        warmup_steps=50,
        num_epochs=args.epochs,
        max_steps=10**9,          # epochs are the real limit here
        batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        seq_len=seq_len,
        checkpoint_dir=args.output_dir,
        eval_every_n_steps=200,
        save_every_n_steps=1000,
        log_every_n_steps=25,
        num_workers=0,
    )

    train_loader = build_sft_dataloader(
        args.sft_data, encoder, seq_len=seq_len,
        batch_size=args.batch_size, num_workers=0,
    )
    val_loader = None
    if args.val_data and os.path.isfile(args.val_data):
        val_loader = build_sft_dataloader(
            args.val_data, encoder, seq_len=seq_len,
            batch_size=args.batch_size, num_workers=0, shuffle=False,
        )

    # lr_decay_steps has to span the run, or the schedule floors at min_lr
    # partway through and the rest of fine-tuning happens at a tenth the rate.
    train_cfg.lr_decay_steps = max(1, len(train_loader) * args.epochs)

    model = VelaLM(
        vocab_size=model_cfg.vocab_size, d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers, n_heads=model_cfg.n_heads, d_ff=model_cfg.d_ff,
        max_seq_len=model_cfg.max_seq_len, dropout=model_cfg.dropout,
        bias=model_cfg.bias, norm_eps=model_cfg.norm_eps,
        tie_weights=model_cfg.tie_weights,
    )
    print(f"Model parameters: {model.num_parameters():,}")

    trainer = Trainer(model, train_loader, train_cfg, val_loader=val_loader)
    # Weights only: fine-tuning starts a fresh schedule and step counter, so
    # restoring the pre-training optimizer state would fight the new LR.
    trainer.load_checkpoint(args.checkpoint, weights_only_model=True)
    print(f"Loaded weights from {args.checkpoint}")

    from training.config import save_config
    save_config(model_cfg, os.path.join(args.output_dir, "model_config.json"))

    trainer.train()


if __name__ == "__main__":
    main()
