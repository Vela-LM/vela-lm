import sys

from tokenizer.pretokenizer import PreTokenizer

sys.stdout.reconfigure(encoding="utf-8")
pre = PreTokenizer()

# Test 1: từ ngắn không đổi
assert pre.pre_tokenize("xin chào thế giới") == ["▁xin", "▁chào", "▁thế", "▁giới"]
assert pre.pre_tokenize("  nhiều   khoảng  trắng ") == ["▁nhiều", "▁khoảng", "▁trắng"]
print("OK: từ ngắn không đổi")

# Test 2: chuỗi dài bị cắt, không mảnh nào vượt max_word_length
url = "https://vnexpress.net/khoa-hoc/mot-bai-viet-rat-dai-ve-tri-tue-nhan-tao-12345.html"
pieces = pre.pre_tokenize(url)
assert len(pieces) > 1
assert max(len(p) for p in pieces) <= pre.max_word_length
print(f"OK: URL {len(url)} ký tự -> {len(pieces)} mảnh, dài nhất {max(len(p) for p in pieces)}")

# Test 3: chỉ mảnh đầu mang '▁', nên decode ghép lại đúng nguyên văn
assert pieces[0].startswith("▁")
assert not any(p.startswith("▁") for p in pieces[1:])
text = f"đọc bài {url} nhé"
restored = "".join(pre.pre_tokenize(text)).replace("▁", " ").strip()
assert restored == text, restored
print("OK: round-trip qua decode")

# Test 4: biên đúng ở ngưỡng
tight = PreTokenizer(max_word_length=5)
assert tight.pre_tokenize("abcd") == ["▁abcd"]          # dài đúng 5 kể cả '▁'
assert tight.pre_tokenize("abcde") == ["▁abcd", "e"]    # dài 6 -> cắt
assert "".join(tight.pre_tokenize("abcdefghijkl")).replace("▁", "") == "abcdefghijkl"
print("OK: biên max_word_length")

# Test 5: cấu hình vô lý bị chặn
try:
    PreTokenizer(max_word_length=1)
    raise AssertionError("expected a ValueError")
except ValueError:
    pass
print("OK: max_word_length không hợp lệ bị từ chối")

print("\nAll tests passed.")
