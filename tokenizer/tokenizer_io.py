import json


def save(vocab: dict[str, float], path: str) -> None:
    # lưu vocab ra json
    data = {
        "vocab_size": len(vocab),
        "vocab": [[token, score] for token, score in vocab.items()]
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"Saved {len(vocab)} tokens to {path}")


def load(path: str) -> dict[str, float]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vocab = {token: score for token, score in data["vocab"]}
    print(f"Loaded {len(vocab)} tokens to {path}")
    return vocab

