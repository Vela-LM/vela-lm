"""
scripts/finetune.py — Supervised fine-tuning (SFT) of VelaLM.

Loads a pre-trained checkpoint and fine-tunes on instruction-response pairs
using the SFTDataset and the standard training loop.

Usage:
    python scripts/finetune.py --checkpoint checkpoints/pretrain_final.pt \
                               --sft-data data/sft/train.jsonl \
                               --output-dir checkpoints/sft
"""

import argparse

from model.lm import VelaLM
from training.config import ModelConfig, TrainingConfig, DataConfig
from training.trainer import Trainer
from data.sft_dataset import build_sft_dataloader

# TODO: Add LoRA / PEFT support for parameter-efficient fine-tuning
# TODO: Implement DPO (Direct Preference Optimization) as an alternative to SFT
# TODO: Add evaluation on a held-out SFT validation set


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Supervised fine-tune VelaLM.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a pre-trained model checkpoint to fine-tune from.",
    )
    parser.add_argument(
        "--sft-data",
        type=str,
        default="data/sft/train.jsonl",
        help="Path to the SFT training JSONL file.",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=None,
        help="Optional path to SFT validation JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints/sft",
        help="Directory to save fine-tuned checkpoints.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of fine-tuning epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate for fine-tuning (typically lower than pre-training).",
    )
    # TODO: Add --lora flag and LoRA rank/alpha arguments
    return parser.parse_args()


def main() -> None:
    """
    Main SFT entry point.

    TODO: Load model from checkpoint.
    TODO: Build SFT dataloader.
    TODO: Configure trainer with fine-tuning hyperparameters and run.
    """
    args = parse_args()

    # Use default configs and override relevant fields
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    train_cfg.learning_rate = args.lr
    train_cfg.num_epochs = args.epochs
    train_cfg.checkpoint_dir = args.output_dir

    print(f"Fine-tuning from checkpoint : {args.checkpoint}")
    print(f"SFT data path               : {args.sft_data}")
    print(f"Output dir                  : {args.output_dir}")

    # TODO: Load tokenizer
    tokenizer = None  # TODO: Load from tokenizer_path

    # TODO: Build model and load pre-trained weights
    model = VelaLM(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers,
        n_heads=model_cfg.n_heads,
    )
    # TODO: model.load_checkpoint(args.checkpoint)

    # TODO: Build SFT dataloader
    # train_loader = build_sft_dataloader(args.sft_data, tokenizer, ...)

    # TODO: Instantiate Trainer and call trainer.train()
    raise NotImplementedError("Fine-tuning script not yet fully wired up")


if __name__ == "__main__":
    main()
