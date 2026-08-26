from collections import Counter

from .normalizer import Normalizer
from .pretokenizer import PreTokenizer
from .unigram import train
from .tokenizer_io import save


class UnigramTrainer:
    def __init__(
        self,
        vocab_size: int = 32000,
        seed_size: int = 1_000_000,
        max_word_length: int = 32,
    ):
        """
        vocab_size: kích thước vocab cuối cùng.
        seed_size: trần số substring của seed vocab (chặn RAM, xem build_seed_vocab).
        max_word_length: cắt nhỏ chuỗi dài như URL trước khi segment.
        """
        self.vocab_size = vocab_size
        self.seed_size = seed_size
        self.normalizer = Normalizer()
        self.pretokenizer = PreTokenizer(max_word_length=max_word_length)

    def count_word_freqs(self, corpus_path: str) -> dict[str, int]:
        word_freqs = Counter()

        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:

                line = self.normalizer.normalize(line.strip())
                if not line: 
                    continue

                words = self.pretokenizer.pre_tokenize(line)
                word_freqs.update(words)

        print(f"Unique words: {len(word_freqs)}")
        print(f"Total word tokens: {sum(word_freqs.values())}")
        return dict(word_freqs)

    def train_from_file(self, corpus_path: str, output_path: str) -> dict[str, float]:

        print(f"Counting word frequencies from {corpus_path}...")
        word_freqs = self.count_word_freqs(corpus_path)

        print(f"\nTraining Unigram LM with vocab_size={self.vocab_size}...")
        vocab = train(word_freqs, self.vocab_size, seed_size=self.seed_size)

        save(vocab, output_path)

        return vocab
    