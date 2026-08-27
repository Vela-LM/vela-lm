import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from .normalizer import Normalizer
from .pretokenizer import PreTokenizer
from .tokenizer_io import save
from .unigram import MAX_DEFAULT_WORKERS, train

# Doc + normalize + pretokenize la phan don nhan cham nhat cua buoc dem tan so:
# 500MB chay het khoang 6 phut. Cac dong doc lap nhau nen chia theo lo dong la
# song song hoa duoc. Worker nhan cau hinh mot lan qua initializer.
_WORKER_NORM: Normalizer | None = None
_WORKER_PRE: PreTokenizer | None = None


def _init_worker(lowercase: bool, max_word_length: int) -> None:
    global _WORKER_NORM, _WORKER_PRE
    _WORKER_NORM = Normalizer(lowercase=lowercase)
    _WORKER_PRE = PreTokenizer(max_word_length=max_word_length)


def _count_lines(lines: list[str]) -> Counter:
    counts = Counter()
    for line in lines:
        line = _WORKER_NORM.normalize(line.strip())
        if not line:
            continue
        counts.update(_WORKER_PRE.pre_tokenize(line))
    return counts


class UnigramTrainer:
    def __init__(
        self,
        vocab_size: int = 32000,
        seed_size: int = 1_000_000,
        max_word_length: int = 32,
        character_coverage: float = 0.9995,
        lowercase: bool = False,
        n_workers: int | None = None,
    ):
        """
        vocab_size: kích thước vocab cuối cùng.
        seed_size: trần số substring của seed vocab (chặn RAM, xem build_seed_vocab).
        max_word_length: cắt nhỏ chuỗi dài như URL trước khi segment.
        character_coverage: tỉ lệ ký tự của corpus được giữ làm ký tự nền.
            Corpus nhiều hệ chữ (Wikipedia tiếng Việt có hàng nghìn chữ Hán)
            sẽ có số ký tự lớn hơn cả vocab_size nếu giữ hết.
        n_workers: số process. None = tự chọn theo số CPU, và tự về 1 khi
            corpus nhỏ. Lưu ý: khi chạy nhiều process, code gọi phải nằm dưới
            `if __name__ == "__main__"` — Windows dùng spawn nên worker sẽ
            import lại module chính.
        """
        self.vocab_size = vocab_size
        self.seed_size = seed_size
        self.max_word_length = max_word_length
        self.character_coverage = character_coverage
        self.lowercase = lowercase
        self.n_workers = n_workers
        self.normalizer = Normalizer(lowercase=lowercase)
        self.pretokenizer = PreTokenizer(max_word_length=max_word_length)

    # Duoi nguong nay, lap pool ton hon phan viec tiet kiem duoc.
    PARALLEL_MIN_BYTES = 8 * 1024 * 1024

    def _resolve_workers(self, corpus_path: str | None = None) -> int:
        if self.n_workers is not None:
            return max(1, self.n_workers)
        if corpus_path and os.path.getsize(corpus_path) < self.PARALLEL_MIN_BYTES:
            return 1
        return max(1, min(MAX_DEFAULT_WORKERS, (os.cpu_count() or 1) - 1))

    def count_word_freqs(self, corpus_path: str, batch_lines: int = 20_000) -> dict[str, int]:
        workers = self._resolve_workers(corpus_path)
        word_freqs = Counter()

        if workers == 1:
            with open(corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = self.normalizer.normalize(line.strip())
                    if not line:
                        continue
                    word_freqs.update(self.pretokenizer.pre_tokenize(line))
        else:
            with ProcessPoolExecutor(
                workers,
                initializer=_init_worker,
                initargs=(self.lowercase, self.max_word_length),
            ) as pool:
                futures = []
                with open(corpus_path, "r", encoding="utf-8") as f:
                    batch: list[str] = []
                    for line in f:
                        batch.append(line)
                        if len(batch) >= batch_lines:
                            futures.append(pool.submit(_count_lines, batch))
                            batch = []
                            # Gioi han so future dang cho, khong thi ca file
                            # se nam trong RAM truoc khi worker kip xu ly.
                            if len(futures) >= workers * 4:
                                for fut in futures:
                                    word_freqs.update(fut.result())
                                futures = []
                    if batch:
                        futures.append(pool.submit(_count_lines, batch))
                for fut in futures:
                    word_freqs.update(fut.result())

        print(f"Unique words: {len(word_freqs)}")
        print(f"Total word tokens: {sum(word_freqs.values())}")
        return dict(word_freqs)

    def train_from_file(self, corpus_path: str, output_path: str) -> dict[str, float]:
        workers = self._resolve_workers(corpus_path)
        print(f"Counting word frequencies from {corpus_path} ({workers} workers)...")
        word_freqs = self.count_word_freqs(corpus_path)

        print(f"\nTraining Unigram LM with vocab_size={self.vocab_size}...")
        vocab = train(
            word_freqs,
            self.vocab_size,
            seed_size=self.seed_size,
            character_coverage=self.character_coverage,
            n_workers=self.n_workers,
        )

        save(vocab, output_path)
        return vocab
