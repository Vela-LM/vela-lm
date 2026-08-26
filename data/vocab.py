"""
vocab.py — Special tokens and the token <-> ID mapping.

The Unigram trainer produces a plain {token: log-prob} dict; it has no notion
of integer IDs. This module turns that dict into the ID space the model embeds,
reserving fixed IDs for the special tokens at the front so that PAD is always 0.

The tokenizer artifact on disk stays exactly what `scripts/train_tokenizer.py`
writes — the ID assignment is derived from it deterministically, so there is no
second file format to keep in sync.
"""

from typing import Dict, List

from tokenizer.tokenizer_io import load as load_unigram_vocab

# IDs are written out rather than implied by position, and are baked into every
# checkpoint: only ever append.
SPECIAL_TOKENS: Dict[str, int] = {
    "<PAD>": 0,
    "<BOS>": 1,
    "<EOS>": 2,
    "<UNK>": 3,
    "<|user|>": 4,
    "<|assistant|>": 5,
}

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"

PAD_ID = SPECIAL_TOKENS[PAD_TOKEN]
BOS_ID = SPECIAL_TOKENS[BOS_TOKEN]
EOS_ID = SPECIAL_TOKENS[EOS_TOKEN]
UNK_ID = SPECIAL_TOKENS[UNK_TOKEN]
USER_ID = SPECIAL_TOKENS[USER_TOKEN]
ASSISTANT_ID = SPECIAL_TOKENS[ASSISTANT_TOKEN]

SPECIAL_TOKEN_IDS = set(SPECIAL_TOKENS.values())


class Vocab:
    """Maps tokens to integer IDs, with special tokens occupying the first IDs."""

    def __init__(self, unigram_vocab: Dict[str, float]):
        """
        Build the ID space from a Unigram vocabulary.

        Args:
            unigram_vocab: {token: log-prob} as produced by tokenizer.unigram.train.
                Special tokens present here are dropped: their IDs come from
                SPECIAL_TOKENS, and leaving them in token_scores would let
                Viterbi emit one as an ordinary piece of text.
        """
        self.token_scores: Dict[str, float] = {
            token: score
            for token, score in unigram_vocab.items()
            if token not in SPECIAL_TOKENS
        }

        # Sorted rather than taken in dict order. Dict order depends on how the
        # vocabulary happened to be built, so re-training the tokenizer or
        # re-serialising the artifact would silently shift every ID and make
        # existing checkpoints decode to nonsense. Ties break on the token so
        # the mapping is reproducible.
        ordered = sorted(self.token_scores.items(), key=lambda kv: (-kv[1], kv[0]))

        self.token_to_id: Dict[str, int] = dict(SPECIAL_TOKENS)
        self.id_to_token: Dict[int, str] = {i: t for t, i in SPECIAL_TOKENS.items()}

        next_id = len(SPECIAL_TOKENS)
        for token, _ in ordered:
            self.token_to_id[token] = next_id
            self.id_to_token[next_id] = token
            next_id += 1

    # -- lookups -------------------------------------------------------------

    def __len__(self) -> int:
        """Vocabulary size, including special tokens. Use this as the model's vocab_size."""
        return len(self.token_to_id)

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_id

    def encode_token(self, token: str) -> int:
        """Return the ID of a token, or UNK_ID if it is not in the vocabulary."""
        return self.token_to_id.get(token, UNK_ID)

    def decode_id(self, token_id: int) -> str:
        """Return the token for an ID, or <UNK> if the ID is out of range."""
        return self.id_to_token.get(token_id, UNK_TOKEN)

    def is_special(self, token_id: int) -> bool:
        return token_id in SPECIAL_TOKEN_IDS

    # -- special token IDs, for code holding a Vocab rather than the module ---

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    @property
    def user_id(self) -> int:
        return USER_ID

    @property
    def assistant_id(self) -> int:
        return ASSISTANT_ID

    # -- construction --------------------------------------------------------

    @classmethod
    def from_file(cls, path: str) -> "Vocab":
        """
        Load a Vocab from a tokenizer artifact written by train_tokenizer.py.

        Args:
            path: Path to the vocab JSON.
        """
        return cls(load_unigram_vocab(path))


__all__: List[str] = [
    "ASSISTANT_ID",
    "ASSISTANT_TOKEN",
    "BOS_ID",
    "BOS_TOKEN",
    "EOS_ID",
    "EOS_TOKEN",
    "PAD_ID",
    "PAD_TOKEN",
    "SPECIAL_TOKENS",
    "SPECIAL_TOKEN_IDS",
    "UNK_ID",
    "UNK_TOKEN",
    "USER_ID",
    "USER_TOKEN",
    "Vocab",
]
