"""
scripts/smoke_test.py — End-to-end check that the v0.1 pipeline is wired up.

Runs the whole chain on the tiny fixture corpus: train a tokenizer, build the
ID space, encode, window the corpus, train through the real Trainer, then
generate and decode. It proves the pieces connect; it does not produce a
usable model.

Usage:
    python -m scripts.smoke_test
"""

import os
import tempfile

import torch

from data.dataset import build_pretraining_dataloader
from data.encoder import Encoder
from data.vocab import Vocab
from inference.generate import decode_output, generate
from model.lm import VelaLM
from tokenizer.trainer import UnigramTrainer
from tokenizer.unigram import train as train_unigram
from training.config import TrainingConfig
from training.trainer import Trainer

CORPUS = "tokenizer/tests/fixtures/sample_corpus.txt"
SEQ_LEN = 24


def main() -> None:
    torch.manual_seed(0)

    print("[1/5] Training tokenizer ...")
    word_freqs = UnigramTrainer(vocab_size=60).count_word_freqs(CORPUS)
    scores = train_unigram(word_freqs, vocab_size=60)

    print("\n[2/5] Building vocab and encoder ...")
    encoder = Encoder(Vocab(scores))
    print(f"  vocab_size = {encoder.vocab_size}")

    with tempfile.TemporaryDirectory() as tmp:
        # The fixture is six lines long, so repeat it into a corpus big enough
        # to cut a few dozen windows out of.
        corpus_dir = f"{tmp}/corpus"
        os.makedirs(corpus_dir)
        with open(CORPUS, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        with open(f"{corpus_dir}/shard.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines * 40))

        print("\n[3/5] Building the dataloader ...")
        loader = build_pretraining_dataloader(
            corpus_dir, encoder, seq_len=SEQ_LEN, batch_size=8, num_workers=0
        )
        print(f"  {len(loader.dataset)} windows of length {SEQ_LEN}")

        print("\n[4/5] Training ...")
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

        config = TrainingConfig(
            learning_rate=3e-3,
            min_lr=3e-4,
            warmup_steps=10,
            lr_decay_steps=200,
            max_steps=200,
            gradient_accumulation_steps=1,
            log_every_n_steps=50,
            eval_every_n_steps=0,
            save_every_n_steps=0,
            device="cpu",
            use_amp=False,
            num_workers=0,
            checkpoint_dir=f"{tmp}/checkpoints",
        )
        trainer = Trainer(model, loader, config)
        first_loss = trainer.evaluate_on(loader)["val_loss"]
        trainer.train()
        final_loss = trainer.evaluate_on(loader)["val_loss"]
        print(f"  loss {first_loss:.4f} -> {final_loss:.4f}")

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

        assert final_loss < first_loss, "loss did not decrease"

    print("\nPipeline smoke test passed.")


if __name__ == "__main__":
    main()
