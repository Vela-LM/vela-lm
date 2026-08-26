from tokenizer.unigram import build_seed_vocab, viterbi_segment, compute_loss, em_step, prune_vocab, train, covered_characters

# Test 1: build_seed_vocab
vocab = build_seed_vocab({"▁hello": 3, "▁world": 2})
assert len(vocab) > 0
assert "▁hello" in vocab
assert "h" in vocab  # single char phải có
print("OK: build_seed_vocab")

# Test 2: viterbi_segment - token nguyên
vocab = {"▁good": -2.0, "▁go": -3.5, "od": -4.0, "o": -3.0, "d": -2.8}
tokens, score = viterbi_segment("▁good", vocab)
assert tokens == ["▁good"]
assert score == -2.0
print("OK: viterbi_segment - token nguyên")

# Test 3: viterbi_segment - phải cắt
vocab = {"▁go": -3.5, "od": -4.0, "o": -3.0, "d": -2.8}
tokens, score = viterbi_segment("▁good", vocab)
assert tokens == ["▁go", "od"]
print("OK: viterbi_segment - cắt nhỏ")

# Test 4: viterbi_segment - fallback
vocab = {"▁go": -3.5}
tokens, score = viterbi_segment("▁good", vocab)
assert score == float("-inf") or all(len(t) == 1 for t in tokens)
print("OK: viterbi_segment - fallback")

# Test 5: round-trip
word_freqs = {"▁hello": 1000, "▁world": 800, "▁help": 500}
final_vocab = train(word_freqs, vocab_size=12)
for word in word_freqs:
    tokens, _ = viterbi_segment(word, final_vocab)
    decoded = "".join(tokens).replace("▁", " ").strip()
    original = word.replace("▁", "")
    assert decoded == original, f"Round-trip fail: {word} -> {decoded}"
print("OK: round-trip")

# Test 6: seed_size chặn RAM mà không đổi kết quả trên corpus nhỏ
import random  # noqa: E402

random.seed(0)
alphabet = "aăâbcdđeêghiklmnoôơpqrstuưvxy"
many = {}
while len(many) < 3000:
    many["▁" + "".join(random.choice(alphabet) for _ in range(random.randint(3, 12)))] = 10

small = {"▁hello": 3, "▁world": 2}
assert build_seed_vocab(small) == build_seed_vocab(small, seed_size=10**9)
print("OK: corpus nhỏ không bị seed_size làm đổi kết quả")

capped = build_seed_vocab(many, seed_size=2_000)
uncapped = build_seed_vocab(many, seed_size=10**9)
assert len(uncapped) > 20_000, len(uncapped)
assert len(capped) <= 2_000 + sum(1 for t in capped if len(t) == 1)
assert all(len(t) == 1 for t in uncapped if t not in capped) or len(capped) < len(uncapped)
# single char luôn sống sót vì fallback của Viterbi dựa vào chúng
assert {t for t in uncapped if len(t) == 1} <= set(capped)
print(f"OK: seed_size chặn vocab ({len(uncapped):,} -> {len(capped):,}), single char được giữ")

# Test 7: character_coverage giu dung phan ky tu pho bien
#
# Hoi quy cho bug tren Wikipedia tieng Viet: corpus co 9.945 ky tu khac nhau
# (chu Han trong tu nguyen Han-Viet, Hangul, Hy Lap...). prune_vocab bao ve moi
# ky tu don, nen rieng ky tu da vuot vocab_size=8000 -> khong bao gio xuong toi
# dich, va moi token ghep bi xoa sach. Vocab ra 100% ky tu don, `xin` bi cat
# thanh ['x','i','n'].
common = {"▁" + w: 50_000 for w in
          ["nghien","cuu","khoa","hoc","cong","nghe","thong","tin","nguoi","viet"]}
rare = {"▁" + chr(0x4E00 + i): 1 for i in range(2000)}
mixed = {**common, **rare}

assert len(covered_characters(mixed, 1.0)) > 2000        # giu het thi rat nhieu
narrow = covered_characters(mixed, 0.99)
assert len(narrow) < 100, len(narrow)                    # 99% chi can vai chuc
assert "n" in narrow and "g" in narrow
print(f"OK: character_coverage (1.0 -> {len(covered_characters(mixed, 1.0))} ky tu, 0.99 -> {len(narrow)})")

# Test 8: vocab dat dung target va van con token ghep
result = train(mixed, vocab_size=2000)
singles = [t for t in result if len(t) == 1]
assert len(result) <= 2000, len(result)
assert len(result) - len(singles) > 500, f"chi co {len(result)-len(singles)} token ghep"
for word in common:
    assert viterbi_segment(word, result)[0] == [word], viterbi_segment(word, result)[0]
print(f"OK: vocab {len(result)} = {len(singles)} ky tu + {len(result)-len(singles)} token ghep")

# Test 9: khong the dat target thi bao loi thay vi am tham tra ve vocab hong
try:
    train(mixed, vocab_size=10)
    raise AssertionError("expected a ValueError")
except ValueError as exc:
    assert "character_coverage" in str(exc)
print("OK: bao loi khi character_coverage chan mat vocab_size")

# Test 10: vong lap phai chay TOI KHI dat vocab_size, khong dung o so vong co dinh
#
# Hoi quy: max_iterations tung la 10 va duoc dung nhu dieu kien dung. Cat 25%
# moi vong thi tu 414.934 chi xuong duoc 23.368 sau 10 vong — tokenizer tren
# Wikipedia VI dung o 22.934 token thay vi 8.000, khong bao gi ca.
wide = {"▁" + w: 20_000 for w in
        ["mot","hai","ba","bon","nam","sau","bay","tam","chin","muoi",
         "nghien","cuu","khoa","hoc","cong","nghe","thong","tin","nguoi","viet"]}
tight = train(wide, vocab_size=200)
assert len(tight) <= 200, f"dung o {len(tight)}, chua toi 200"
print(f"OK: chay toi khi dat target ({len(tight)} <= 200)")

print("\nAll tests passed.")