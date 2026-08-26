import tempfile
from pathlib import Path

from tokenizer.unigram import train, viterbi_segment
from tokenizer.tokenizer_io import save, load

word_freqs = {
    "▁hello": 1000,
    "▁world": 800,
    "▁help":  500,
    "▁hell":  200,
}

vocab = train(word_freqs, vocab_size=12)

with tempfile.TemporaryDirectory() as tmp:
    vocab_path = str(Path(tmp) / "vocab.json")
    save(vocab, vocab_path)
    loaded_vocab = load(vocab_path)

print("\nViterbi check:")
test_words = ["▁hello", "▁world", "▁help", "▁hero"]
for word in test_words:
    tokens_original, score_original = viterbi_segment(word, vocab)
    tokens_loaded, score_loaded = viterbi_segment(word, loaded_vocab)
    match = "OK" if tokens_original == tokens_loaded else "FAIL"
    print(f"    {match}: {word:15} -> {tokens_original}")