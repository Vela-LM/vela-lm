import unicodedata
""""Mục đích của hàm này là normalize text, lọc text bẩn để bắt đầu đưa vào tokenize"""

class Normalizer:
    def __init__(self, lowercase: bool = False):
        self.lowercase = lowercase

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)

        if self.lowercase:
            text = text.lower()

        text = "".join(
        ch if (unicodedata.category(ch) != "Cc" or ch in "\t\n") else " "
        for ch in text
        )   

        text = " ".join(text.split())

        return text


