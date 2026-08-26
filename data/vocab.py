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

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"

# Order matters: these IDs are baked into checkpoints, so only ever append.
SPECIAL_TOKENS: List[str] = [
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
]


class Vocab:
    """Maps tokens to integer IDs, with special tokens occupying the first IDs."""

    def __init__(self, scores: Dict[str, float]):
        """
        Build the ID space from a Unigram vocabulary.

        Args:
            scores: {token: log-prob} as produced by tokenizer.unigram.train.
                    Any special token present here is ignored; specials always
                    come from SPECIAL_TOKENS so their IDs stay fixed.
        """
        self.scores = {t: s for t, s in scores.items() if t not in set(SPECIAL_TOKENS)}

        # Most probable tokens get the lowest IDs; ties broken by the token
        # itself so the mapping is reproducible across runs.
        ordered = sorted(self.scores.items(), key=lambda kv: (-kv[1], kv[0]))

        self.id_to_token: List[str] = list(SPECIAL_TOKENS) + [t for t, _ in ordered]
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_token)}

    # -- special token IDs ---------------------------------------------------

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def user_id(self) -> int:
        return self.token_to_id[USER_TOKEN]

    @property
    def assistant_id(self) -> int:
        return self.token_to_id[ASSISTANT_TOKEN]

    @property
    def special_ids(self) -> List[int]:
        return [self.token_to_id[t] for t in SPECIAL_TOKENS]

    # -- lookups -------------------------------------------------------------

    def __len__(self) -> int:
        """Vocabulary size, including special tokens. Use this for the model's vocab_size."""
        return len(self.id_to_token)

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_id

    def id_of(self, token: str) -> int:
        """Return the ID of a token, or the UNK ID if it is not in the vocabulary."""
        return self.token_to_id.get(token, self.unk_id)

    def token_of(self, token_id: int) -> str:
        """Return the token for an ID, or UNK if the ID is out of range."""
        if 0 <= token_id < len(self.id_to_token):
            return self.id_to_token[token_id]
        return UNK_TOKEN

    def is_special(self, token_id: int) -> bool:
        return token_id < len(SPECIAL_TOKENS)

    # -- construction --------------------------------------------------------

    @classmethod
    def from_file(cls, path: str) -> "Vocab":
        """
        Load a Vocab from a tokenizer artifact written by train_tokenizer.py.

        Args:
            path: Path to the vocab JSON.
        """
        return cls(load_unigram_vocab(path))
