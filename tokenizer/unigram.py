import math
from collections import Counter


def build_seed_vocab(
        word_freqs: dict[str, int],
        max_length: int = 16
) -> dict[str, float]:
    # Đếm số lần xuất hiện của từng substring
    char_freqs = Counter()

    for word, freq in word_freqs.items():
        # mỗi word lấy độ tất cả sub strings có độ dài <= max_length
        for start in range(len(word)):
            for end in range(start +1, min(start + max_length +1, len(word) + 1)):
                substring = word[start:end]
                char_freqs[substring] += freq

    total = sum(char_freqs.values()) # tổng toàn bộ counts

    # Convert sang log-prob
    # log(count / total) = xác suất token này dxuaast hiện trong tất cả substrings 
    vocab = {
        token: math.log(count / total)
        for token, count in char_freqs.items()
    }

    return vocab

def viterbi_segment(
        word: str,
        vocab: dict[str, float]
)   ->  tuple[list[str], float]:
    n = len(word)

    NEG_INF = float("-inf")
    dp = [NEG_INF] * (n + 1)
    dp[0] = 0.0
    backtrack = [-1] * (n + 1)


    for i in range(1, n + 1):
        for j in range(i):
            token = word[j:i]

            if token not in vocab:
                continue


            score = dp[j] + vocab[token]

            if score > dp[i]:
                dp[i] = score
                backtrack[i] = j

    # Fallback nếu không thấy path hoàn chỉnh
    if dp[n] == NEG_INF:
        tokens = list(word)
        score = sum(vocab.get(ch, -20.0)for ch in word)
        return tokens, score
    
    # Backtrack từ cuối về đầu
    tokens = []
    i = n
    while i > 0:
        j = backtrack[i]
        tokens.append(word[j:i])
        i = j

    tokens.reverse()
    return tokens, dp[n]



