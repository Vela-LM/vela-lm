import re

WHITESPACE_TOKENIZE = re.compile(r"\S+") # match bất kỳ chuỗi ký tự nào không phải whitespace

# Cắt theo whitespace nên URL, hashtag, chuỗi base64 hay code dính liền đều
# thành một "word" duy nhất dài hàng chục ký tự. Viterbi là O(n^2) theo độ dài
# word, còn sampler thì tệ hơn nữa, nên một cái URL trong corpus crawl đủ để
# làm chậm hẳn quá trình. Chia nhỏ những chuỗi như vậy.
DEFAULT_MAX_WORD_LENGTH = 32


class PreTokenizer:
    def __init__(self, max_word_length: int = DEFAULT_MAX_WORD_LENGTH):
        """
        max_word_length: độ dài tối đa của một word sau khi thêm '▁'.
            Chuỗi dài hơn bị cắt thành nhiều mảnh; chỉ mảnh đầu mang '▁' để
            decode ghép lại vẫn ra đúng chuỗi gốc.
        """
        if max_word_length < 2:
            raise ValueError("max_word_length phải >= 2")
        self.max_word_length = max_word_length

    def pre_tokenize(self, text: str) -> list[str]:
        words = []
        for match in WHITESPACE_TOKENIZE.finditer(text):
            word = "▁" + match.group()

            if len(word) <= self.max_word_length:
                words.append(word)
                continue

            # Mảnh đầu giữ '▁', các mảnh sau không, để "".join(...) khôi phục
            # nguyên văn và decode không chèn thêm dấu cách.
            words.append(word[: self.max_word_length])
            rest = word[self.max_word_length :]
            for start in range(0, len(rest), self.max_word_length):
                words.append(rest[start : start + self.max_word_length])

        return words
