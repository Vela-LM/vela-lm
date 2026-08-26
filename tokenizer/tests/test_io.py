import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from unigram import train, viterbi_segment
from tokenizer_io import save, load

word_freqs = {
    "▁hello": 1000,
    "▁world": 800,
    "▁help":  500,
    "▁hell":  200,
}

vocab = train(word_freqs, vocab_size=12)

save(vocab, "vocab_phase2.json")

loaded_vocab  = load("vocab_phase2.json")

print("\nViterbi check:")
test_words = ["▁hello", "▁world", "▁help", "▁hero"]
for word in test_words:
    tokens_original, score_original = viterbi_segment(word, vocab)
    tokens_loaded, score_loaded = viterbi_segment(word, loaded_vocab)
    match = "OK" if tokens_original == tokens_loaded else "FAIL"
    print(f"    {match}: {word:15} -> {tokens_original}")