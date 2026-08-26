import math
import random

from .unigram import viterbi_segment

NEG_INF = float("-inf")


def _logaddexp(a: float, b: float) -> float:
    """log(exp(a) + exp(b)), tính ổn định số học và chịu được -inf."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def get_all_paths(
        word: str,
        vocab: dict[str, float]
) -> list[tuple[list[str], float]]:
    """
    Liệt kê MỌI cách segment của word.

    Số path tăng theo hàm mũ với độ dài word (~2^(n-1)): 17 ký tự đã là 8.192
    path, 24 ký tự là 327.680. Hàm này chỉ để tham chiếu và test trên word
    ngắn — sample_segment không dùng nó nữa.
    """

    n = len(word)

    all_paths = [[] for _ in range (n + 1)]
    all_paths[0] = [([], 0.0)]

    for i in range (1, n + 1):
        for j in range(i):
            token = word[j:i]
            if token not in vocab:
                continue
            for prev_path, prev_score in all_paths[j]:
                new_path = prev_path + [token]
                new_score = prev_score + vocab[token]
                all_paths[i].append((new_path, new_score))

    return all_paths[n]


def _forward_scores(word: str, vocab: dict[str, float], alpha: float) -> list[float]:
    """
    forward[i] = logsumexp score của mọi cách segment word[:i], đã nhân alpha.

    Đây là bản log-space của thuật toán forward: thay vì giữ từng path riêng lẻ
    thì gộp chúng lại tại mỗi vị trí, nên chi phí là O(n^2) chứ không phải O(2^n).
    """
    n = len(word)
    forward = [NEG_INF] * (n + 1)
    forward[0] = 0.0

    for i in range(1, n + 1):
        total = NEG_INF
        for j in range(i):
            if forward[j] == NEG_INF:
                continue
            token = word[j:i]
            if token not in vocab:
                continue
            total = _logaddexp(total, forward[j] + alpha * vocab[token])
        forward[i] = total

    return forward


def sample_segment(
    word: str,
    vocab: dict[str, float],
    alpha: float = 0.1
) -> list[str]:
    """
    Lấy mẫu một segmentation theo P(x)^alpha (Kudo 2018).

    alpha -> 0   : gần uniform, segmentation rất ngẫu nhiên
    alpha -> inf : gần Viterbi, luôn chọn path tốt nhất

    Chạy forward một lượt để gộp score, rồi backward-sample từng ranh giới.
    Phân phối thu được đúng bằng phân phối trên toàn bộ path, nhưng không bao
    giờ phải liệt kê chúng.
    """
    forward = _forward_scores(word, vocab, alpha)
    n = len(word)

    # Không có path hoàn chỉnh (ký tự lạ, OOV): để Viterbi lo phần fallback
    if forward[n] == NEG_INF:
        tokens, _ = viterbi_segment(word, vocab)
        return tokens

    tokens = []
    i = n
    while i > 0:
        # P(ranh giới trước ở j) = exp(forward[j] + alpha*score(token) - forward[i])
        r = random.random()
        cumulative = 0.0
        chosen_j, chosen_token = None, None

        for j in range(i):
            if forward[j] == NEG_INF:
                continue
            token = word[j:i]
            if token not in vocab:
                continue

            chosen_j, chosen_token = j, token  # giữ ứng viên cuối phòng sai số float
            cumulative += math.exp(forward[j] + alpha * vocab[token] - forward[i])
            if r <= cumulative:
                break

        tokens.append(chosen_token)
        i = chosen_j

    tokens.reverse()
    return tokens
