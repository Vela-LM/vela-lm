"""Shared model loading and artifact validation for VelaLM inference clients."""

import json
from pathlib import Path

import torch

from data.encoder import Encoder
from model.lm import VelaLM
from scripts.finetune import infer_tie_weights


def load_model(checkpoint_path: str | Path, device: torch.device) -> VelaLM:
    """Rebuild an eval-mode VelaLM from a checkpoint and its saved config."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
    config_path = checkpoint_path.with_name("model_config.json")
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    elif "model_config" in checkpoint:
        config = checkpoint["model_config"]
    else:
        raise ValueError(f"No model config beside {checkpoint_path} or inside it.")
    model = VelaLM(
        vocab_size=config["vocab_size"], d_model=config["d_model"], n_layers=config["n_layers"],
        n_heads=config["n_heads"], d_ff=config["d_ff"], max_seq_len=config["max_seq_len"],
        dropout=0.0, bias=config.get("bias", False), norm_eps=config.get("norm_eps", 1e-5),
        tie_weights=infer_tie_weights(state),
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_encoder_for_checkpoint(tokenizer_path: str | Path, checkpoint_path: str | Path) -> Encoder:
    """Load a tokenizer only when its vocabulary matches the model checkpoint."""
    encoder = Encoder.from_file(str(tokenizer_path))
    validate_checkpoint_tokenizer(checkpoint_path, encoder)
    return encoder


def validate_checkpoint_tokenizer(checkpoint_path: str | Path, encoder: Encoder) -> None:
    """Raise a clear error before an incompatible tokenizer reaches the model."""
    checkpoint_path = Path(checkpoint_path)
    config_path = checkpoint_path.with_name("model_config.json")
    if config_path.exists():
        vocab_size = json.loads(config_path.read_text(encoding="utf-8"))["vocab_size"]
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint.get("model_config")
        if config is None:
            raise ValueError(f"No model config beside {checkpoint_path} or inside it.")
        vocab_size = config["vocab_size"]
    if len(encoder.vocab) != vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary size {len(encoder.vocab)} does not match "
            f"checkpoint vocabulary size {vocab_size}."
        )
