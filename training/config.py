"""
training/config.py — Hyperparameter configuration for VelaLM training.

Defines dataclasses for model architecture, training, and data pipeline
hyperparameters. Supports loading from YAML/JSON config files.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List
import json
import os

# TODO: Add YAML loading support via PyYAML
# TODO: Validate config fields (e.g., assert n_heads divides d_model)
# TODO: Add W&B sweep-compatible config serialization


@dataclass
class ModelConfig:
    """Architecture hyperparameters for VelaLM."""

    vocab_size: int = 32_000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: Optional[int] = None          # defaults to 4 * d_model inside the model
    max_seq_len: int = 2048
    dropout: float = 0.1
    bias: bool = False
    norm_eps: float = 1e-5

    # TODO: Add RoPE config (base, scaling factor)
    # TODO: Add GQA config (num_kv_heads)


@dataclass
class TrainingConfig:
    """Training loop and optimizer hyperparameters."""

    # Optimizer
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    # LR schedule
    warmup_steps: int = 2000
    lr_decay_steps: int = 100_000
    min_lr: float = 3e-5

    # Training duration
    max_steps: int = 100_000
    num_epochs: Optional[int] = None     # use max_steps if None

    # Batch / sequence
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    seq_len: int = 2048

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_steps: int = 1000
    eval_every_n_steps: int = 500
    keep_last_n_checkpoints: int = 3

    # Mixed precision
    use_amp: bool = True
    dtype: str = "bfloat16"             # 'float16' or 'bfloat16'

    # Hardware
    device: str = "cuda"
    num_workers: int = 4
    seed: int = 42

    # Logging
    log_every_n_steps: int = 10
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None

    # TODO: Add DeepSpeed / FSDP config options


@dataclass
class DataConfig:
    """Data pipeline configuration."""

    train_data_path: str = "data/processed/train"
    val_data_path: str = "data/processed/val"
    tokenizer_path: str = "tokenizer/artifacts"

    # SFT-specific
    sft_data_path: Optional[str] = None
    prompt_template: str = "alpaca"

    # TODO: Add support for mixing multiple datasets with sampling weights


def load_config(config_path: str) -> dict:
    """
    Load a JSON configuration file and return as a dict.

    Args:
        config_path: Path to the JSON config file.

    Returns:
        Dict of configuration values.

    TODO: Merge with defaults and validate all required fields.
    TODO: Add YAML support.
    """
    with open(config_path, "r") as f:
        return json.load(f)


def save_config(config, output_path: str) -> None:
    """
    Serialize a config dataclass to a JSON file.

    Args:
        config: A dataclass instance (ModelConfig, TrainingConfig, etc.).
        output_path: Path to write the JSON file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(asdict(config), f, indent=2)
