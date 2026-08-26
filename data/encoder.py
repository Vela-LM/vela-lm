"""
encoder.py — Text <-> token ID conversion.

Ties the tokenizer pieces together into the interface the datasets and the
inference code use: normalize -> pre-tokenize -> segment -> map to IDs.

Segmentation is Viterbi (deterministic) by default. Passing sample=True switches
to subword-regularization sampling (Kudo 2018), which is what you want during
pre-training but never at inference time.
"""

from typing import List, Optional

from tokenizer.normalizer import Normalizer
from tokenizer.pretokenizer import PreTokenizer
from tokenizer.sampler import sample_segment
from tokenizer.unigram import viterbi_segment

from data.vocab import SPECIAL_TOKENS, Vocab

# TODO: Cache segmentation of frequent words to speed up corpus encoding
# TODO: Add a fast batch encoder that parallelises across documents


class Encoder:
    """Encodes text into token IDs and decodes them back."""

    def __init__(
        self,
        vocab: Vocab,
        lowercase: bool = False,
        sample_alpha: float = 0.1,
    ):
        """
        Initialize the encoder.

        Args:
            vocab: The Vocab holding both segmentation scores and the ID map.
            lowercase: Whether the normalizer should lowercase input text.
            sample_alpha: Alpha used when sample=True. Lower is more random;
                higher approaches Viterbi.
        """
        self.vocab = vocab
        self.sample_alpha = sample_alpha
        self.normalizer = Normalizer(lowercase=lowercase)
        self.pretokenizer = PreTokenizer()

    @classmethod
    def from_file(cls, path: str, **kwargs) -> "Encoder":
        """Build an Encoder directly from a tokenizer artifact path."""
        return cls(Vocab.from_file(path), **kwargs)

    def tokenize(self, text: str, sample: bool = False) -> List[str]:
        """
        Normalize, pre-tokenize, and segment text into subword tokens.

        Args:
            text: Raw input text.
            sample: Use subword-regularization sampling instead of Viterbi.

        Returns:
            List of subword token strings.
        """
        text = self.normalizer.normalize(text)
        if not text:
            return []

        tokens: List[str] = []
        for word in self.pretokenizer.pre_tokenize(text):
            if sample:
                tokens.extend(sample_segment(word, self.vocab.token_scores, self.sample_alpha))
            else:
                segmented, _ = viterbi_segment(word, self.vocab.token_scores)
                tokens.extend(segmented)
        return tokens

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        sample: bool = False,
    ) -> List[int]:
        """
        Encode text to a list of token IDs.

        Args:
            text: Raw input text.
            add_bos: Prepend the BOS token ID.
            add_eos: Append the EOS token ID.
            sample: Use subword-regularization sampling instead of Viterbi.

        Returns:
            List of integer token IDs. Characters outside the vocabulary map to UNK.
        """
        ids = [self.vocab.encode_token(t) for t in self.tokenize(text, sample=sample)]

        if add_bos:
            ids.insert(0, self.vocab.bos_id)
        if add_eos:
            ids.append(self.vocab.eos_id)
        return ids

    def encode_batch(
        self,
        texts: List[str],
        add_bos: bool = False,
        add_eos: bool = False,
        sample: bool = False,
    ) -> List[List[int]]:
        """Encode a list of texts. See `encode` for the arguments."""
        return [self.encode(t, add_bos=add_bos, add_eos=add_eos, sample=sample) for t in texts]

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """
        Decode token IDs back to text.

        Args:
            ids: List of integer token IDs.
            skip_special: Drop special tokens instead of rendering them.

        Returns:
            The decoded string. The '▁' word-boundary marker becomes a space.
        """
        tokens = []
        for token_id in ids:
            if skip_special and self.vocab.is_special(token_id):
                continue
            tokens.append(self.vocab.decode_id(token_id))

        return "".join(tokens).replace("▁", " ").strip()

    def encode_chat(
        self,
        instruction: str,
        response: Optional[str] = None,
        add_eos: bool = True,
        sample: bool = False,
    ) -> List[int]:
        """
        Encode one instruction/response turn using the chat template.

            <|user|> {instruction} <|assistant|> {response} <EOS>

        Args:
            instruction: The user turn.
            response: The assistant turn. Omit it to build a generation prompt
                that ends right after <|assistant|>.
            add_eos: Append EOS after the response (ignored when response is None).
            sample: Use subword-regularization sampling instead of Viterbi.

        Returns:
            List of integer token IDs.
        """
        ids = [self.vocab.user_id]
        ids.extend(self.encode(instruction, sample=sample))
        ids.append(self.vocab.assistant_id)

        if response is not None:
            ids.extend(self.encode(response, sample=sample))
            if add_eos:
                ids.append(self.vocab.eos_id)
        return ids

    @property
    def vocab_size(self) -> int:
        """Vocabulary size to pass as the model's `vocab_size`."""
        return len(self.vocab)


__all__ = ["Encoder", "Vocab", "SPECIAL_TOKENS"]
