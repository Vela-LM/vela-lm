import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from trainer import UnigramTrainer
from collections import Counter

corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "sample_corpus.txt")

trainer = UnigramTrainer(vocab_size=20)
vocab = trainer.train_from_file(corpus_path, "tokenizer/tests/fixtures/sample_vocab.json")

print("\nFinal vocab:")
for token, score in sorted(vocab.items(), key=lambda x: x[1], reverse=True):
    print(f"    {repr(token):20} -> {score:.4f}")
