"""
scripts/sweep_penalty_samples.py — Dump sample answers per repetition penalty.

Used to pick the minimal illustration for the README: the worst penalty-
computed artifact that needs the fewest chars to show it.

Usage:
    python -m scripts.sweep_penalty_samples --checkpoint checkpoints/sft-v0.4/final.pt \
        --tokenizer tokenizer/artifacts/vocab-vi-16k.json --penalties 1.0 1.3 1.8
"""

import argparse
import sys

import torch

from data.encoder import Encoder
from inference.generate import decode_output, generate
from scripts.ask import load_model

SAMPLES = [
    "Kể tên ba loại trái cây.",
    "Mùa thu là một ngày đẹp trời, với những cơn gió mạnh và đầy sức sống.",
    "Thủ đô của Việt Nam là gì?",
    "Viết một câu về mùa thu.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump penalty samples.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--tokenizer", type=str, default="tokenizer/artifacts/vocab-vi-16k.json"
    )
    parser.add_argument("--penalties", type=float, nargs="+", default=[1.0, 1.3, 1.8])
    parser.add_argument("--max-new-tokens", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = Encoder.from_file(args.tokenizer)
    model = load_model(args.checkpoint, device)

    for penalty in args.penalties:
        print(f"\npenalty={penalty}")
        print("=" * max(1, len(f"penalty={penalty}")))
        for question in SAMPLES:
            # The "Mùa thu là..." sample is a raw continuation prompt, not a
            # chat turn — test continuation rather than chat wrapping.
            if question.startswith("Mùa thu là"):
                ids = torch.tensor([encoder.encode(question)], device=device)
            else:
                ids = torch.tensor([encoder.encode_chat(question)], device=device)

            out = generate(
                model,
                ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=penalty,
                eos_token_id=encoder.vocab.eos_id,
                pad_token_id=encoder.vocab.pad_id,
            )
            answer = decode_output(out[0][ids.shape[1] :].tolist(), encoder)
            print(f"  Q: {question}")
            print(f"  A: {answer.strip() or '(rong)'}")
            print()


if __name__ == "__main__":
    main()
