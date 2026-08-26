import unicodedata

from scripts.prepare_data import clean_document, iter_clean_documents

# Test 1: nhieu dong gop thanh mot, heading Wikipedia bi bo
raw = "Mo dau bai viet.\n\n = Lich su = \n\nNoi dung phan lich su.\n\n== Tham khao ==\nCuoi bai."
assert clean_document(raw) == "Mo dau bai viet. Noi dung phan lich su. Cuoi bai."
print("OK: gop dong + bo heading")

# Test 2: NFC. Tieng Viet co ca dang to hop va dung san; neu khong chuan hoa thi
# tokenizer coi chung la hai chuoi khac nhau.
decomposed = unicodedata.normalize("NFD", "tiếng Việt")
assert decomposed != "tiếng Việt"
assert clean_document(decomposed) == "tiếng Việt"
print("OK: chuan hoa NFC")

# Test 3: khoang trang thua bi gom lai
assert clean_document("a   b\t\tc\n\n\nd") == "a b c d"
assert clean_document("   \n\n  ") == ""
print("OK: gom khoang trang")


def fake(*texts):
    return [{"text": t} for t in texts]


# Test 4: loc theo do dai, loc trung lap chinh xac
long_a = "A" * 300
long_b = "B" * 300
docs = list(iter_clean_documents(fake(long_a, "ngan", long_a, long_b), "text", 200, None))
assert docs == [long_a, long_b], docs
print("OK: loc ngan + loc trung")

# Test 5: --limit-mb dung lai dung cho
big = ["X" * 100_000 for _ in range(50)]
# moi doc khac nhau mot ky tu de khong bi dedup
big = [b[:-1] + chr(65 + i) for i, b in enumerate(big)]
capped = list(iter_clean_documents(fake(*big), "text", 200, 250_000))
assert 2 <= len(capped) <= 4, len(capped)
print(f"OK: dung o limit ({len(capped)} doc cho ngan sach 250KB)")

# Test 6: ban ghi thieu field text khong lam vo
docs = list(iter_clean_documents([{"other": "x"}, {"text": None}, {"text": long_a}], "text", 200, None))
assert docs == [long_a]
print("OK: ban ghi thieu/None duoc bo qua")

print("\nAll tests passed.")
