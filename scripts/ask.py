"""
scripts/ask.py — Ask a fine-tuned checkpoint a set of questions.

The number that matters at the end of a run is not val loss, it is whether the
model answers. This loads an SFT checkpoint and prints answers to a fixed
question set, so two runs can be compared on the same prompts.

Repetition penalty defaults to 1.3, which a 15-question sweep at v0.2 found
best. Values at or above 1.8 look good to a metric that only asks "did it
stop", because EOS is the one token never penalised -- it never appears in a
prompt -- so it wins by default and the model returns empty answers.

Usage:
    python -m scripts.ask --checkpoint checkpoints/sft-v0.3/final.pt
    python -m scripts.ask --checkpoint ... --penalty 1.3 --question "Xin chào?"
"""

import argparse
import json
import os

import torch

from data.encoder import Encoder
from inference.generate import decode_output, generate
from model.lm import VelaLM
from scripts.finetune import infer_tie_weights

DEFAULT_QUESTIONS = [
    "Xin chào, bạn là ai?",
    "Thủ đô của Việt Nam là gì?",
    "Sông dài nhất Việt Nam là sông nào?",
    "Kể tên ba loại trái cây.",
    "Liệt kê bốn mùa trong năm.",
    "Trí tuệ nhân tạo là gì?",
    "Tại sao bầu trời có màu xanh?",
    "Viết một câu về mùa thu.",
    "Giải thích ngắn gọn về quang hợp.",
    "Một năm có bao nhiêu tháng?",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Ask a checkpoint some questions.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint to load.")
    parser.add_argument(
        "--tokenizer", type=str, default="tokenizer/artifacts/vocab-vi.json", help="Tokenizer artifact."
    )
    parser.add_argument("--penalty", type=float, default=1.3, help="Repetition penalty.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument(
        "--question", action="append", default=None, help="Ask this instead of the default set; repeatable."
    )
    return parser.parse_args()


def load_model(checkpoint_path: str, device: torch.device) -> VelaLM:
    """
    Rebuild the model from the checkpoint's own config and load its weights.

    Args:
        checkpoint_path: Path to a .pt checkpoint.
        device: Device to place the model on.

    Returns:
        The model in eval mode.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # Trainer.save_checkpoint writes the weights under "model". Guessing the
    # key and falling back to the whole checkpoint loads nothing at all, and
    # with strict=False that surfaces only as fluent-looking garbage.
    if "model" in ckpt:
        state = ckpt["model"]
    elif "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    cfg_path = os.path.join(os.path.dirname(checkpoint_path), "model_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    elif "model_config" in ckpt:
        cfg = ckpt["model_config"]
    else:
        raise SystemExit(f"No model config beside {checkpoint_path} or inside it.")

    model = VelaLM(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"],
        max_seq_len=cfg["max_seq_len"],
        dropout=0.0,
        bias=cfg.get("bias", False),
        norm_eps=cfg.get("norm_eps", 1e-5),
        # Read off the weights rather than the sidecar: a checkpoint predating
        # tie_weights would otherwise pick up today's default.
        tie_weights=infer_tie_weights(state),
    )
    # strict: a wrong key here means random weights and plausible-looking
    # nonsense, which is far worse than a traceback.
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main() -> None:
    """Load the checkpoint and print an answer per question."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = Encoder.from_file(args.tokenizer)
    model = load_model(args.checkpoint, device)
    print(f"[ask] {args.checkpoint}  penalty={args.penalty}  device={device}\n")

    questions = args.question or DEFAULT_QUESTIONS
    for question in questions:
        ids = torch.tensor([encoder.encode_chat(question)], device=device)
        with torch.no_grad():
            out = generate(
                model,
                ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.penalty,
                eos_token_id=encoder.vocab.eos_id,
                pad_token_id=encoder.vocab.pad_id,
            )
        answer = decode_output(out[0][ids.shape[1]:].tolist(), encoder)
        print(f"  {question}")
        print(f"    -> {answer.strip() or '(rong)'}\n")


if __name__ == "__main__":
    main()
