"""
scripts/smoke_test.py — End-to-end check that the v0.1 pipeline is wired up.

Runs the whole chain on the tiny fixture corpus: train a tokenizer, build the
ID space, encode text, train a small model for a few steps, then generate and
decode. It proves the pieces connect; it does not produce a usable model.

Usage:
    python -m scripts.smoke_test
"""

import torch

from data.encoder import Encoder
from data.vocab import Vocab
from inference.generate import decode_output, generate
from model.lm import VelaLM
from tokenizer.trainer import UnigramTrainer
from tokenizer.unigram import train as train_unigram

CORPUS = "tokenizer/tests/fixtures/sample_corpus.txt"
SEQ_LEN = 24
STEPS = 200


def main() -> None:
    torch.manual_seed(0)

    print("[1/5] Training tokenizer ...")
    word_freqs = UnigramTrainer(vocab_size=60).count_word_freqs(CORPUS)
    scores = train_unigram(word_freqs, vocab_size=60)

    print("\n[2/5] Building vocab and encoder ...")
    encoder = Encoder(Vocab(scores))
    print(f"  vocab_size = {encoder.vocab_size}")

    print("\n[3/5] Encoding corpus ...")
    with open(CORPUS, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    ids: list[int] = []
    for line in lines * 40:
        ids.extend(encoder.encode(line, add_bos=True, add_eos=True))
    print(f"  {len(ids)} token IDs from {len(lines)} unique lines")

    # PretrainingDataset is still a stub, so batch inline. This is exactly the
    # contract it must implement: labels are an unshifted copy of input_ids.
    n_seq = len(ids) // SEQ_LEN
    batch = torch.tensor(ids[: n_seq * SEQ_LEN]).view(n_seq, SEQ_LEN)
    print(f"  {n_seq} sequences of length {SEQ_LEN}")

    print("\n[4/5] Training a small model ...")
    model = VelaLM(
        vocab_size=encoder.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        max_seq_len=SEQ_LEN,
        dropout=0.0,
    )
    print(f"  parameters = {model.num_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first_loss = None
    for step in range(STEPS):
        loss, _ = model(batch, labels=batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if first_loss is None:
            first_loss = loss.item()
        if step % 50 == 0:
            print(f"  step {step:3d}  loss {loss.item():.4f}")
    print(f"  loss {first_loss:.4f} -> {loss.item():.4f}")

    print("\n[5/5] Generating ...")
    prompt_ids = encoder.encode(lines[0].split()[0], add_bos=True)
    out = generate(
        model,
        torch.tensor([prompt_ids]),
        max_new_tokens=16,
        do_sample=False,
        eos_token_id=encoder.vocab.eos_id,
        pad_token_id=encoder.vocab.pad_id,
    )
    print(f"  prompt : {decode_output(prompt_ids, encoder)!r}")
    print(f"  output : {decode_output(out[0].tolist(), encoder)!r}")

    assert loss.item() < first_loss, "loss did not decrease"
    print("\nPipeline smoke test passed.")


if __name__ == "__main__":
    main()
