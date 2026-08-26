import math
from collections import Counter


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
    vocab: dict[str, float]
) -> float:
    """
    Tính tổng log-prob của toàn bộ corpus với vocab hiện tại.
    Dùng để đo chất lượng vocab: loss càng ít âm thì vocab càng tốt.
    Gọi trước và sau EM để verify vocab đang improve.
    """
    total_loss = 0.0

    for word, freq in word_freqs.items():
        _, score = viterbi_segment(word, vocab)
        # Nhân với freq vì word xuất hiện freq lần trong corpus
        total_loss += score * freq

    return total_loss


def em_step(
    word_freqs: dict[str, int],
    vocab: dict[str, float]
) -> dict[str, float]:
    """
    Một iteration của EM algorithm:

    E-step: chạy Viterbi trên toàn corpus, đếm token nào được dùng bao nhiêu lần
    M-step: cập nhật log-prob dựa trên count thực tế

    Token không được dùng lần nào sẽ bị xóa khỏi vocab (count = 0).
    Ngoại lệ: single chars luôn được giữ lại làm safety net cho fallback.
    """
    # E-step: đếm số lần mỗi token được Viterbi chọn
    token_counts = Counter()

    for word, freq in word_freqs.items():
        tokens, _ = viterbi_segment(word, vocab)
        for token in tokens:
            # Nhân với freq vì word xuất hiện freq lần trong corpus
            token_counts[token] += freq

    # M-step: normalize counts thành log-prob mới
    total = sum(token_counts.values())

    new_vocab = {}
    for token, count in token_counts.items():
        # Chỉ update token đang có trong vocab
        # Token mới không được tự nhiên xuất hiện
        if token in vocab:
            new_vocab[token] = math.log(count / total)

    # Bảo vệ single chars dù count = 0
    # Single chars là safety net cuối cùng cho fallback
    # Nếu mất single chars, tokenizer không encode được OOV characters
    for token, score in vocab.items():
        if len(token) == 1 and token not in new_vocab:
            new_vocab[token] = score  # giữ nguyên score cũ

    return new_vocab


def prune_vocab(
    word_freqs: dict[str, int],
    vocab: dict[str, float],
    target_size: int
) -> dict[str, float]:
    """
    Thu nhỏ vocab về target_size bằng cách xóa token đóng góp ít nhất.
    Token có log-prob thấp nhất = ít được dùng nhất = xóa trước.

    Single chars không bao giờ bị xóa vì chúng là safety net của fallback.
    Pruning chỉ xóa multi-char tokens.
    """

    # Single chars được bảo vệ tuyệt đối
    protected = {token for token in vocab if len(token) == 1}

    # Chỉ những token dài hơn 1 ký tự mới có thể bị xóa
    prunable = {
        token: score
        for token, score in vocab.items()
        if token not in protected
    }

    # Không cần prune nếu vocab đã đủ nhỏ
    if len(vocab) <= target_size:
        return vocab

    # Tính số token cần xóa
    # min() để tránh xóa nhiều hơn số token có thể xóa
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
    num_iterations: int = 10,
    num_sub_iterations: int = 2,
    seed_size: int = 1_000_000,
) -> dict[str, float]:
    """
    Full training loop: EM + pruning cho đến khi đạt vocab_size.

    Quy trình:
    1. Tạo seed vocab từ tất cả substrings (~3-10x vocab_size)
    2. Lặp: EM vài lần -> prune -> EM vài lần -> prune -> ...
    3. Dừng khi vocab đạt target size
    4. Final EM pass để stabilize log-probs

    num_sub_iterations: số lần EM chạy trước mỗi lần prune
    Chạy vài lần EM trước khi prune giúp vocab converge
    tốt hơn là prune ngay sau 1 lần EM.

    seed_size: trần số substring của seed vocab, dùng để chặn RAM trên corpus
    lớn. Xem build_seed_vocab.
    """

    #1 seed vocab
    vocab = build_seed_vocab(word_freqs, seed_size=seed_size)
    print(f"Seed vocab size: {len(vocab)}")
    print(f"Initial loss: {compute_loss(word_freqs, vocab):.4f}")

    #2 EM + prune loop
    for iteration in range(num_iterations):
        # Chạy EM vài lần trước khi prune
        for _ in range(num_sub_iterations):
            vocab = em_step(word_freqs, vocab)

        loss = compute_loss(word_freqs, vocab)
        print(f"Iteration {iteration + 1}: vocab={len(vocab)}, loss={loss:.4f}")

        # Prune nếu vẫn còn lớn hơn target
        if len(vocab) > vocab_size:
            vocab = prune_vocab(word_freqs, vocab, target_size=vocab_size)
            print(f"    After prune: vocab={len(vocab)}")

        # Dừng sớm nếu đã đạt target
        if len(vocab) <= vocab_size:
            break

    #3 final EM pass để stabilize log-probs sau lần prune cuối
    for _ in range(num_sub_iterations):
        vocab = em_step(word_freqs, vocab)

    print(f"\nFinal vocab size: {len(vocab)}")
    print(f"Final loss: {compute_loss(word_freqs, vocab):.4f}")

    return vocab