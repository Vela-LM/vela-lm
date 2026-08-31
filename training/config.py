"""
training/config.py — Hyperparameter configuration for VelaLM training.

Defines dataclasses for model architecture, training, and data pipeline
hyperparameters. Supports loading from YAML/JSON config files.
"""

from dataclasses import asdict, dataclass, fields
from typing import Optional
import json
import os

# TODO: Add YAML loading support via PyYAML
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
    tie_weights: bool = True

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
    # Evaluation runs the whole val loader unless this caps it. A held-out set
    # sized for a large corpus is far bigger than a loss estimate needs: at
    # v0.3 scale the uncapped pass was ~926 batches, and at one eval per 2000
    # steps that is ~45 minutes of an overnight run spent re-measuring the
    # same number. 0 or None means no cap.
    max_eval_batches: Optional[int] = 50

    # Mixed precision
    use_amp: bool = True
    dtype: str = "bfloat16"             # 'float16' or 'bfloat16'

    # Hardware
    device: str = "cuda"
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    allow_tf32: bool = True
    use_compile: bool = False
    compile_backend: str = "aot_eager"
    compile_mode: str = "default"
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
    tokenizer_path: str = "tokenizer/artifacts/vocab.json"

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

    TODO: Add YAML support.
    """
    # encoding tuong minh: tren Windows, open() mac dinh dung codepage
    # cua locale (cp1252) chu khong phai UTF-8, nen mot duong dan hay
    # gia tri co dau se doc sai ma khong bao loi.
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_overrides(config, overrides: dict):
    """
    Apply a dict of values onto a config dataclass, in place.

    Args:
        config: A dataclass instance (ModelConfig, TrainingConfig, DataConfig).
        overrides: Field name to value. Unknown fields are an error rather than
            a silent no-op, so a typo in a config file does not quietly leave a
            hyperparameter at its default.

    Returns:
        The same config instance.
    """
    known = {f.name for f in fields(config)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(
            f"Unknown {type(config).__name__} field(s): {', '.join(unknown)}"
        )

    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def validate_model_config(config: "ModelConfig") -> None:
    """
    Check the architecture constraints the model asserts on at runtime.

    Args:
        config: The ModelConfig to check.

    Raises:
        ValueError: If the configuration cannot build a valid model.
    """
    if config.d_model % config.n_heads != 0:
        raise ValueError(
            f"d_model={config.d_model} is not divisible by n_heads={config.n_heads}"
        )
    if config.vocab_size < 1:
        raise ValueError(f"vocab_size must be positive, got {config.vocab_size}")
    if config.max_seq_len < 2:
        raise ValueError(f"max_seq_len must be at least 2, got {config.max_seq_len}")


def build_configs(config_path: Optional[str] = None):
    """
    Build the three config dataclasses, applying a JSON file if given.

    The file is expected to hold up to three sections — "model", "training" and
    "data" — each a dict of field overrides.

    Args:
        config_path: Path to a JSON config file, or None for pure defaults.

    Returns:
        Tuple of (ModelConfig, TrainingConfig, DataConfig).
    """
    model_cfg, train_cfg, data_cfg = ModelConfig(), TrainingConfig(), DataConfig()

    if config_path:
        raw = load_config(config_path)
        unknown = sorted(set(raw) - {"model", "training", "data"})
        if unknown:
            raise ValueError(f"Unknown config section(s): {', '.join(unknown)}")

        apply_overrides(model_cfg, raw.get("model", {}))
        apply_overrides(train_cfg, raw.get("training", {}))
        apply_overrides(data_cfg, raw.get("data", {}))

    validate_model_config(model_cfg)
    return model_cfg, train_cfg, data_cfg


def save_config(config, output_path: str) -> None:
    """
    Serialize a config dataclass to a JSON file.

    Args:
        config: A dataclass instance (ModelConfig, TrainingConfig, etc.).
        output_path: Path to write the JSON file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2, ensure_ascii=False)
