import os
import tempfile
from pathlib import Path

from tokenizer.trainer import UnigramTrainer

corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "sample_corpus.txt")

# fixture co 25 ky tu nen vocab_size phai lon hon con so do
trainer = UnigramTrainer(vocab_size=60)
with tempfile.TemporaryDirectory() as tmp:
    vocab = trainer.train_from_file(corpus_path, str(Path(tmp) / "sample_vocab.json"))

print("\nFinal vocab:")
for token, score in sorted(vocab.items(), key=lambda x: x[1], reverse=True):
    print(f"    {repr(token):20} -> {score:.4f}")
