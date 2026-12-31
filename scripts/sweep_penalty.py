"""
scripts/sweep_penalty.py — Sweep repetition penalty on an SFT checkpoint.

Repeats the v0.2 protocol from the README (15 questions across greetings,
facts, lists, explanations, creative prompts and arithmetic; greedy; 60
tokens) and reports the same five metrics per penalty: usable answers
(no answer under five tokens), empty, ran to the token limit, distinct-3,
and mean logprob — the model's probability of its own output *without*
the penalty applied, i.e. the fluency price paid for diversity.

Usage:
    python -m scripts.sweep_penalty --checkpoint checkpoints/sft-v0.4/final.pt \
        --tokenizer tokenizer/artifacts/vocab-vi-16k.json
"""

import argparse
import math
import sys

import torch

from data.encoder import Encoder
from inference.generate import generate
from scripts.ask import load_model

QUESTIONS = [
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
    "2 cộng 3 bằng bao nhiêu?",
    "Nước sôi ở bao nhiêu độ C?",
    "Kể một câu chuyện ngắn về chú mèo.",
    "Bạn có thể giúp gì cho tôi?",
    "Viết một bài thơ ngắn về biển.",
]


def distinct_3(tokens) -> float:
    """Fraction of unique trigrams; 1.0 = no three-token repetition."""
    if len(tokens) < 3:
        return 1.0
    grams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return len(set(grams)) / len(grams)


def mean_logprob(model, encoder, question, answer_ids, device) -> float:
    """
    Mean token logprob the unpenalised model assigns to its own answer.

    Forward once over prompt + answer; gather the model's distribution at each
    answer position and average. This is the README's fluency proxy: it is
    measured WITHOUT the penalty so it shows how unnatural the penalty forced
    the output to become.
    """
    prompt_ids = encoder.encode_chat(question)
    ids = torch.tensor([prompt_ids + list(answer_ids)], device=device)
    with torch.no_grad():
        # ids[:, :-1] drops the last token, so logits already predicts
        # positions 0..len(ids)-2 — no extra :-1 here, or the slice comes up
        # one row short of the answer and the gather runs out of range.
        _, logits = model(ids[:, : -1])
    target_logits = logits[0, len(prompt_ids) - 1 :]
    log_probs = torch.log_softmax(target_logits, dim=-1)
    taken = log_probs[torch.arange(len(answer_ids)), torch.tensor(answer_ids)]
    return taken.mean().item()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep repetition penalty.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--tokenizer", type=str, default="tokenizer/artifacts/vocab-vi-16k.json"
    )
    parser.add_argument(
        "--penalties", type=float, nargs="+", default=[1.0, 1.2, 1.3, 1.5, 1.8, 2.5]
    )
    parser.add_argument("--max-new-tokens", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = Encoder.from_file(args.tokenizer)
    model = load_model(args.checkpoint, device)
    prompts = [encoder.encode_chat(q) for q in QUESTIONS]

    header = f"{'penalty':>8} {'usable':>8} {'empty':>6} {'ran on':>7} {'distinct-3':>11} {'mean logprob':>13}"
    print(header)
    print("-" * len(header))

    for penalty in args.penalties:
        usable = empty = ran_on = short = 0
        d3_acc = lp_acc = 0.0
        for question, prompt_ids in zip(QUESTIONS, prompts):
            ids = torch.tensor([prompt_ids], device=device)
            out = generate(
                model,
                ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,  # greedy, per the v0.2 protocol
                repetition_penalty=penalty,
                eos_token_id=encoder.vocab.eos_id,
                pad_token_id=encoder.vocab.pad_id,
            )
            answer = out[0][ids.shape[1] :].tolist()
            # Drop the EOS itself; it is a terminator, not content.
            terminated = encoder.vocab.eos_id in answer
            if terminated:
                answer = answer[: answer.index(encoder.vocab.eos_id)]

            # v0.2 protocol: usable = terminated on its own, with at least
            # five tokens of content. Running to the limit is a loop, not a
            # usable answer, even though it has plenty of tokens.
            if len(answer) == 0:
                empty += 1
            elif not terminated:
                ran_on += 1
            elif len(answer) < 5:
                short += 1
            else:
                usable += 1

            d3_acc += distinct_3(answer)
            lp_acc += mean_logprob(model, encoder, question, answer, device) if answer else 0.0

        n = len(QUESTIONS)
        print(
            f"{penalty:>8.1f} {usable:>5}/{n:<2} {empty:>6} {ran_on:>7} "
            f"{d3_acc / n:>11.3f} {lp_acc / n:>13.3f}  (short: {short})"
        )


if __name__ == "__main__":
    main()
