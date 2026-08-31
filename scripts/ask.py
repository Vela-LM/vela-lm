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
import sys

import torch

from data.encoder import Encoder
from inference.generate import decode_output, generate
from inference.service import load_encoder_for_checkpoint, load_model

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

# DEFAULT_QUESTIONS = [
#     "Tóc màu nào sang nhất.",
#     "Ai là người tạo ra bạn.",
#     "Mày có bị Gay không?.",
# ]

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
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed; omit for random sampling.")
    parser.add_argument(
        "--question", action="append", default=None, help="Ask this instead of the default set; repeatable."
    )
    return parser.parse_args()


def main() -> None:
    """Load the checkpoint and print an answer per question."""
    # Vietnamese questions and answers contain characters cp1252 consoles
    # cannot print; the same fix as train_tokenizer.py.
    sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.checkpoint, device)
    encoder = load_encoder_for_checkpoint(args.tokenizer, args.checkpoint)
    print(f"[ask] {args.checkpoint}  penalty={args.penalty}  device={device}\n")

    questions = args.question or DEFAULT_QUESTIONS
    for question in questions:
        ids = torch.tensor([encoder.encode_chat(question)], device=device)
        generator = torch.Generator(device=device).manual_seed(args.seed) if args.seed is not None else None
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
                generator=generator,
            )
        answer = decode_output(out[0][ids.shape[1]:].tolist(), encoder)
        print(f"  {question}")
        print(f"    -> {answer.strip() or '(rong)'}\n")


if __name__ == "__main__":
    main()
