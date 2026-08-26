"""
Kiem tra duong song song cua EM cho ket qua giong het don nhan.

Phai co `if __name__ == "__main__"`: multiprocessing dung spawn tren Windows
va macOS, worker se import lai module chinh. Mot script phang khong co guard
se chay lai chinh no trong tung worker roi de pool long nhau -> BrokenProcessPool.
"""

import random
import time

from tokenizer.unigram import _chunked, _resolve_workers, build_seed_vocab, compute_loss, em_step


def make_corpus(n_words: int) -> dict[str, int]:
    random.seed(0)
    alphabet = "aăâbcdđeêghiklmnoôơpqrstuưvxy"
    words = set()
    while len(words) < n_words:
        words.add("▁" + "".join(random.choice(alphabet) for _ in range(random.randint(3, 10))))
    return {w: random.randint(1, 500) for w in words}


def main() -> None:
    # Test 1: chia chunk khong lam mat hay nhan doi phan tu
    items = list(range(1000))
    for n in (1, 3, 7, 64):
        chunks = _chunked(items, n)
        assert [x for c in chunks for x in c] == items
        assert len(chunks) <= n + 1
    print("OK: _chunked bao toan du lieu")

    # Test 2: viec nho thi chay don nhan, khong tra gia lap pool
    assert _resolve_workers(None, 100) == 1
    assert _resolve_workers(4, 100) == 4
    assert _resolve_workers(None, 10_000_000) > 1
    print("OK: _resolve_workers")

    corpus = make_corpus(60_000)
    vocab = build_seed_vocab(corpus, seed_size=200_000)
    print(f"corpus {len(corpus):,} tu, seed vocab {len(vocab):,}")

    # Test 3: em_step song song ra ket qua GIONG HET don nhan
    t0 = time.time(); serial = em_step(corpus, vocab, None, 1); t_serial = time.time() - t0
    t0 = time.time(); par = em_step(corpus, vocab, None, 8); t_par = time.time() - t0
    assert serial.keys() == par.keys(), "vocab khac nhau"
    worst = max(abs(serial[k] - par[k]) for k in serial)
    assert worst < 1e-12, f"score lech {worst}"
    print(f"OK: em_step song song trung khop (lech toi da {worst:.1e})")
    print(f"    don nhan {t_serial:.2f}s -> 8 process {t_par:.2f}s  ({t_serial/t_par:.1f}x)")

    # Test 4: compute_loss cung vay
    t0 = time.time(); loss_serial = compute_loss(corpus, vocab, 1); t_serial = time.time() - t0
    t0 = time.time(); loss_par = compute_loss(corpus, vocab, 8); t_par = time.time() - t0
    rel = abs(loss_serial - loss_par) / abs(loss_serial)
    assert rel < 1e-12, f"lech tuong doi {rel:.1e}: {loss_serial} vs {loss_par}"
    print(f"OK: compute_loss song song trung khop (lech tuong doi {rel:.1e})")
    print(f"    don nhan {t_serial:.2f}s -> 8 process {t_par:.2f}s  ({t_serial/t_par:.1f}x)")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
