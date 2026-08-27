import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

# Toan bo chi phi cua EM nam o Viterbi tren tung word, va cac word doc lap nhau,
# nen chia theo word la song song hoa duoc. Worker nhan vocab mot lan qua
# initializer thay vi kem theo moi chunk — vocab hang trieu entry, pickle lai
# cho tung chunk se ton hon phan tinh toan.
_WORKER_VOCAB: dict[str, float] | None = None


def _init_worker(vocab: dict[str, float]) -> None:
    global _WORKER_VOCAB
    _WORKER_VOCAB = vocab


def _count_chunk(items: list[tuple[str, int]]) -> Counter:
    """E-step tren mot phan corpus: dem token nao duoc Viterbi chon."""
    counts = Counter()
    for word, freq in items:
        tokens, _ = viterbi_segment(word, _WORKER_VOCAB)
        for token in tokens:
            counts[token] += freq
    return counts


def _loss_chunk(items: list[tuple[str, int]]) -> float:
    """Tong log-prob cua mot phan corpus."""
    return sum(viterbi_segment(word, _WORKER_VOCAB)[1] * freq for word, freq in items)


# Windows chi co spawn, nen moi worker nhan mot ban sao day du cua vocab qua
# pipe. Them worker la them mot lan pickle ca trieu entry, va qua mot diem thi
# chi phi do lan at phan tinh toan tiet kiem duoc. Do tren 1,9 trieu tu,
# i7-12700KF 20 luong:
#
#   workers        1      4      6      8     12     19
#   seed 1M     1.00x  2.57x  2.80x  2.51x  2.44x  1.93x
#   seed 200k   1.00x  3.63x  5.01x  6.23x  6.48x  4.68x
#
# Diem toi uu dich theo kich thuoc vocab, nhung 8 nam trong khoang 11% cua ca
# hai va khong can luat thich ung voi nguong tu nghi ra.
MAX_DEFAULT_WORKERS = 8

# Duoi nguong nay, lap pool va chuyen vocab ton hon phan viec tiet kiem duoc:
# 60.000 tu voi seed vocab 200.000 do duoc 8 process CHAM gap doi mot process.
PARALLEL_MIN_WORDS = 1_000_000


def _resolve_workers(n_workers: int | None, n_items: int) -> int:
    """
    So process nen dung. Tra ve 1 khi viec qua nho de khoi tra gia khoi tao pool.
    """
    if n_workers is not None:
        return max(1, n_workers)
    if n_items < PARALLEL_MIN_WORDS:
        return 1
    return max(1, min(MAX_DEFAULT_WORKERS, (os.cpu_count() or 1) - 1))


def _chunked(items: list, n_chunks: int) -> list[list]:
    """Chia deu items thanh n_chunks phan."""
    size = max(1, math.ceil(len(items) / n_chunks))
    return [items[i : i + size] for i in range(0, len(items), size)]


def covered_characters(
        word_freqs: dict[str, int],
        coverage: float = 0.9995,
) -> set[str]:
    """
    Tap ky tu chiem `coverage` phan tram so lan xuat hien trong corpus.

    Wikipedia tieng Viet chua hang nghin chu Han (nguyen tu cua tu Han-Viet),
    Hangul, Hy Lap, A Rap... Bao ve tat ca ky tu don se lam san vocab vuot qua
    ca vocab_size mong muon. SentencePiece giai quyet bang character_coverage:
    ky tu hiem bi bo han va roi ve UNK.

    word_freqs: {"▁hello": 1000, ...}
    returns:    tap ky tu duoc giu lai
    """
    counts = Counter()
    for word, freq in word_freqs.items():
        for ch in word:
            counts[ch] += freq

    total = sum(counts.values())
    if total == 0:
        return set()

    kept: set[str] = set()
    seen = 0
    for ch, count in counts.most_common():
        kept.add(ch)
        seen += count
        if seen / total >= coverage:
            break
    return kept


def build_seed_vocab(
        word_freqs: dict[str, int],
        max_length: int = 16,
        seed_size: int = 1_000_000,
        chunk_size: int = 100_000,
) -> dict[str, float]:
    """
    Tạo vocab ban đầu từ substrings của corpus.
    Vocab này to hơn target vocab_size nhiều lần (thường 3-10x),
    sau đó EM + pruning sẽ thu nhỏ dần về target.

    word_freqs: {"▁hello": 1000, "▁world": 800, ...}
    returns:    {"▁h": -2.1, "▁he": -1.8, ..., "h": -2.3, ...}

    seed_size giới hạn số substring giữ lại. Đếm hết mọi substring của mọi
    word rồi mới cắt sẽ ngốn RAM theo kích thước corpus: 100k unique word đã
    là 2 triệu entry, 5 triệu word thì ~100 triệu entry (~17GB). Thay vào đó
    counter được prune định kỳ nên RAM bị chặn trên bởi seed_size.

    Với corpus nhỏ (tổng substring chưa chạm ngưỡng prune) kết quả giống hệt
    như khi đếm hết rồi mới cắt.
    """

    # Đếm số lần xuất hiện của từng substring
    # Mỗi substring được đếm nhân với frequency của word chứa nó
    char_freqs = Counter()

    # Ngưỡng prune đặt cao hơn seed_size để substring chưa kịp tích luỹ count
    # không bị loại oan ngay lần prune đầu.
    prune_at = seed_size * 4
    keep_after_prune = seed_size * 2

    def prune(counter: Counter) -> Counter:
        """Giữ substring phổ biến nhất, single char thì giữ vô điều kiện."""
        singles = {t: c for t, c in counter.items() if len(t) == 1}
        top = dict(counter.most_common(keep_after_prune))
        top.update(singles)  # single char là safety net của fallback
        return Counter(top)

    items = list(word_freqs.items())
    for start in range(0, len(items), chunk_size):
        for word, freq in items[start : start + chunk_size]:
            # Lấy tất cả substrings có độ dài từ 1 đến max_length
            # max_length=16 là đủ cho hầu hết morpheme có nghĩa
            # Giới hạn để tránh memory explosion với corpus lớn
            for begin in range(len(word)):
                stop = min(begin + max_length + 1, len(word) + 1)
                for end in range(begin + 1, stop):
                    char_freqs[word[begin:end]] += freq

        if len(char_freqs) > prune_at:
            char_freqs = prune(char_freqs)

    if len(char_freqs) > seed_size:
        singles = {t: c for t, c in char_freqs.items() if len(t) == 1}
        kept = dict(char_freqs.most_common(seed_size))
        kept.update(singles)
        char_freqs = Counter(kept)

    # Tổng toàn bộ counts, dùng để normalize thành xác suất
    total = sum(char_freqs.values())

    # Convert sang log-prob: log(count / total)
    # Dùng log thay vì prob thông thường để tránh underflow
    # khi nhân nhiều xác suất nhỏ với nhau (câu dài 20+ token)
    # log(A * B) = log(A) + log(B) -> cộng thay vì nhân
    vocab = {
        token: math.log(count / total)
        for token, count in char_freqs.items()
    }

    return vocab


def viterbi_segment(
        word: str,
        vocab: dict[str, float]
) -> tuple[list[str], float]:
    """
    Tìm segmentation tối ưu cho một word bằng Viterbi DP.

    Thay vì thử tất cả 2^(n-1) cách cắt (exponential),
    Viterbi giải trong O(n^2) bằng cách fill bảng dp từng vị trí.

    dp[i] = log-prob tốt nhất để segment word[:i]
    backtrack[i] = điểm bắt đầu của token kết thúc tại i

    Ví dụ: word = "▁good", dp[5] = score tốt nhất cho "▁good"
    """
    n = len(word)

    NEG_INF = float("-inf")

    # Khởi tạo tất cả -inf vì chưa tìm được cách segment nào
    dp = [NEG_INF] * (n + 1)

    # dp[0] = 0.0: chuỗi rỗng không cần token nào, score = 0
    dp[0] = 0.0

    # backtrack[i] = j: token cuối kết thúc tại i bắt đầu từ j
    backtrack = [-1] * (n + 1)

    for i in range(1, n + 1):
        for j in range(i):
            token = word[j:i]

            # Bỏ qua token không có trong vocab
            if token not in vocab:
                continue

            # Tổng score = score tốt nhất của word[:j] + score của token này
            # Đây là phép cộng log-prob thay vì nhân prob
            score = dp[j] + vocab[token]

            # Giữ lại nếu score cao hơn (ít âm hơn) hiện tại
            if score > dp[i]:
                dp[i] = score
                backtrack[i] = j  # lưu điểm bắt đầu để backtrack sau

    # Fallback: nếu không tìm được path hoàn chỉnh từ đầu đến cuối
    # Xảy ra khi có ký tự lạ không có trong vocab (OOV, emoji, v.v.)
    # Tách từng ký tự, dùng score mặc định -20.0 cho ký tự không có trong vocab
    if dp[n] == NEG_INF:
        tokens = list(word)
        score = sum(vocab.get(ch, -20.0) for ch in word)
        return tokens, score

    # Backtrack từ cuối về đầu để reconstruct path tối ưu
    tokens = []
    i = n
    while i > 0:
        j = backtrack[i]
        tokens.append(word[j:i])  # token từ vị trí j đến i
        i = j                     # nhảy về vị trí j

    # Reverse vì backtrack từ cuối về đầu
    tokens.reverse()
    return tokens, dp[n]


def compute_loss(
    word_freqs: dict[str, int],
    vocab: dict[str, float],
    n_workers: int | None = None,
) -> float:
    """
    Tính tổng log-prob của toàn bộ corpus với vocab hiện tại.
    Dùng để đo chất lượng vocab: loss càng ít âm thì vocab càng tốt.
    Gọi trước và sau EM để verify vocab đang improve.
    """
    items = list(word_freqs.items())
    workers = _resolve_workers(n_workers, len(items))

    if workers == 1:
        return sum(viterbi_segment(w, vocab)[1] * f for w, f in items)

    chunks = _chunked(items, workers * 4)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(vocab,)) as pool:
        return sum(pool.map(_loss_chunk, chunks))


def em_step(
    word_freqs: dict[str, int],
    vocab: dict[str, float],
    protected: set[str] | None = None,
    n_workers: int | None = None,
) -> dict[str, float]:
    """
    Một iteration của EM algorithm:

    E-step: chạy Viterbi trên toàn corpus, đếm token nào được dùng bao nhiêu lần
    M-step: cập nhật log-prob dựa trên count thực tế

    Token không được dùng lần nào sẽ bị xóa khỏi vocab (count = 0).
    Ngoại lệ: ký tự trong `protected` luôn được giữ làm safety net cho fallback.
    Mặc định `protected` là mọi ký tự đơn, nhưng trên corpus nhiều hệ chữ thì
    nên truyền vào kết quả của covered_characters — xem docstring hàm đó.
    """
    items = list(word_freqs.items())
    workers = _resolve_workers(n_workers, len(items))

    # E-step: đếm số lần mỗi token được Viterbi chọn
    if workers == 1:
        _init_worker(vocab)
        token_counts = _count_chunk(items)
    else:
        token_counts = Counter()
        chunks = _chunked(items, workers * 4)
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(vocab,)) as pool:
            for partial in pool.map(_count_chunk, chunks):
                token_counts.update(partial)

    # M-step: normalize counts thành log-prob mới
    total = sum(token_counts.values())

    new_vocab = {}
    for token, count in token_counts.items():
        # Chỉ update token đang có trong vocab
        # Token mới không được tự nhiên xuất hiện
        if token in vocab:
            new_vocab[token] = math.log(count / total)

    # Bảo vệ ký tự nền dù count = 0. Nếu mất chúng, tokenizer không encode
    # được ký tự OOV vì fallback của Viterbi dựa vào đây.
    for token, score in vocab.items():
        if len(token) == 1 and token not in new_vocab:
            if protected is None or token in protected:
                new_vocab[token] = score

    return new_vocab


def prune_vocab(
    word_freqs: dict[str, int],
    vocab: dict[str, float],
    target_size: int,
    protected: set[str] | None = None,
) -> dict[str, float]:
    """
    Thu nhỏ vocab về target_size bằng cách xóa token đóng góp ít nhất.
    Token có log-prob thấp nhất = ít được dùng nhất = xóa trước.

    Ký tự trong `protected` không bao giờ bị xóa vì chúng là safety net của
    fallback. Mặc định là mọi ký tự đơn — nhưng trên corpus nhiều hệ chữ, số
    ký tự đơn có thể lớn hơn cả target_size, khiến vocab không bao giờ xuống
    tới đích và mọi token ghép bị xóa sạch. Truyền covered_characters vào để
    chỉ giữ phần ký tự thực sự cần.
    """

    if len(vocab) <= target_size:
        return vocab

    keep_always = {
        token for token in vocab
        if len(token) == 1 and (protected is None or token in protected)
    }

    prunable = {
        token: score
        for token, score in vocab.items()
        if token not in keep_always
    }

    n_remove = min(len(vocab) - target_size, len(prunable))

    # Sort theo score tăng dần (âm nhất trước)
    # Token có score thấp nhất = ít được dùng nhất -> xóa trước
    sorted_prunable = sorted(prunable.items(), key=lambda x: x[1])
    tokens_to_remove = {token for token, _ in sorted_prunable[:n_remove]}

    return {
        token: score
        for token, score in vocab.items()
        if token not in tokens_to_remove
    }


def train(
    word_freqs: dict[str, int],
    vocab_size: int,
    max_iterations: int = 100,
    num_sub_iterations: int = 2,
    seed_size: int = 1_000_000,
    character_coverage: float = 0.9995,
    shrink_factor: float = 0.75,
    n_workers: int | None = None,
) -> dict[str, float]:
    """
    Full training loop: EM + pruning cho đến khi đạt vocab_size.

    Quy trình:
    1. Chọn tập ký tự nền theo character_coverage
    2. Tạo seed vocab từ substrings phổ biến nhất
    3. Lặp: EM vài lần -> prune bớt shrink_factor -> ...
    4. Final EM pass để stabilize log-probs

    shrink_factor: mỗi vòng chỉ cắt vocab còn ngần này, thay vì nhảy thẳng về
    vocab_size. Cắt một phát từ hàng trăm nghìn token xuống vài nghìn sẽ xoá
    gần như toàn bộ token ghép và chỉ còn lại ký tự đơn.

    max_iterations: trần an toàn chống lặp vô hạn, KHÔNG phải điều kiện dừng.
    Vòng lặp chạy tới khi vocab đạt vocab_size. Với shrink_factor 0.75, đi từ
    ~400k xuống 8k cần khoảng 14 vòng — đặt trần 10 sẽ dừng giữa chừng ở 23k
    mà không báo gì.

    n_workers: số process cho E-step. None = tự chọn theo số CPU, và chạy đơn
    nhân khi corpus nhỏ để khỏi trả giá khởi tạo pool.
    """
    protected = covered_characters(word_freqs, character_coverage)
    print(f"Character coverage {character_coverage}: giu {len(protected)} ky tu")

    if len(protected) >= vocab_size:
        raise ValueError(
            f"character_coverage={character_coverage} giu {len(protected)} ky tu, "
            f"khong the dat vocab_size={vocab_size}. Ha character_coverage hoac "
            f"nang vocab_size."
        )

    #1 seed vocab
    vocab = build_seed_vocab(word_freqs, seed_size=seed_size)
    print(f"Seed vocab size: {len(vocab)}")
    print(f"Initial loss: {compute_loss(word_freqs, vocab, n_workers):.4f}")

    #2 EM + prune loop, chạy tới khi đạt vocab_size
    reached = False
    for iteration in range(max_iterations):
        for _ in range(num_sub_iterations):
            vocab = em_step(word_freqs, vocab, protected, n_workers)

        loss = compute_loss(word_freqs, vocab, n_workers)
        print(f"Iteration {iteration + 1}: vocab={len(vocab)}, loss={loss:.4f}")

        if len(vocab) <= vocab_size:
            reached = True
            break

        # Cắt dần thay vì nhảy thẳng về đích
        step_target = max(vocab_size, int(len(vocab) * shrink_factor))
        pruned = prune_vocab(word_freqs, vocab, step_target, protected)
        if len(pruned) >= len(vocab):
            # Không cắt thêm được nữa: đã chạm sàn ký tự nền
            print(f"    Khong the cat them, dung o {len(vocab)}")
            break
        vocab = pruned
        print(f"    After prune: vocab={len(vocab)}")

    if not reached and len(vocab) > vocab_size:
        print(
            f"CANH BAO: dung o {len(vocab)} token, chua dat vocab_size={vocab_size} "
            f"sau {max_iterations} vong. Nang max_iterations hoac shrink_factor."
        )

    #3 final EM pass để stabilize log-probs sau lần prune cuối
    for _ in range(num_sub_iterations):
        vocab = em_step(word_freqs, vocab, protected, n_workers)

    print(f"\nFinal vocab size: {len(vocab)}")
    print(f"Final loss: {compute_loss(word_freqs, vocab, n_workers):.4f}")

    return vocab
