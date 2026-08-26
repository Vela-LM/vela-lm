import math
import random

from .unigram import viterbi_segment

# TODO: get_all_paths enumerates every segmentation, which is exponential in
# word length. Replace with forward-filtering / backward-sampling over the
# Viterbi lattice (O(n^2)) before running this on a real corpus.


def get_all_paths(
        word: str,
        vocab: dict[str, float]
) -> list[tuple[list[str], float]]:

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


def sample_segment(
    word: str,
    vocab: dict[str, float],
    alpha: float = 0.1
) -> list[str]:
    """
    Lấy mẫu một segmentation theo P(x)^alpha (Kudo 2018).

    alpha -> 0   : gần uniform, segmentation rất ngẫu nhiên
    alpha -> inf : gần Viterbi, luôn chọn path tốt nhất
    """

    paths = get_all_paths(word, vocab)

    if not paths:
        tokens, _ = viterbi_segment(word, vocab)
        return tokens

    # log P(x)^alpha = alpha * log P(x)
    scores = [score * alpha for _, score in paths]

    max_score = max(scores)
    probs = [math.exp(s - max_score) for s in scores]
    total = sum(probs)
    probs = [p / total for p in probs]

    r = random.random()
    cumulative = 0.0
    for (tokens, _), prob in zip(paths, probs):
        cumulative += prob
        if r <= cumulative:
            return tokens

    return paths[-1][0]
