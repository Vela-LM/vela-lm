import re

WHITESPACE_TOKENIZE = re.compile(r"\S+") # match bất kỳ chuỗi ký tự nào không phải whitespace

class PreTokenizer:
    def pre_tokenize(self, text: str) -> list[str]:
        words = []
        for match in WHITESPACE_TOKENIZE.finditer(text):
            words.append("▁" + match.group())
        return words

