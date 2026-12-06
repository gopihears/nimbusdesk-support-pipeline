"""Embedding and token counting behind one small interface (decision D5).

* MiniLMEmbedder: the real model (sentence-transformers/paraphrase-MiniLM-L6-v2, 384 dims).
  Used in Colab, where torch is preinstalled. Its max sequence is 128 tokens, which is why
  children are capped at 128 model tokens: longer text would be silently truncated when embedded.
* TokenizerOnly: exact MiniLM token counts without torch (tokenizers package), plus a
  lexical stand-in for similarity. Lets chunk sizes be checked on machines without torch.
* HashEmbedder: deterministic, dependency-free stand-in for unit tests.

Chunking and indexing only call count_tokens() and encode(); they never import a model.
"""

from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from . import config

log = logging.getLogger("nimbus.embedding")
_WORD = re.compile(r"\w+|[^\w\s]")


class Embedder(Protocol):
    name: str
    dimension: int

    def count_tokens(self, text: str) -> int: ...

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised vectors, shape (len(texts), dimension)."""
        ...


def _hash_vectors(texts: list[str], dimension: int) -> np.ndarray:
    """Bag-of-words feature hashing. Similar wording gives similar vectors; no model needed."""
    out = np.zeros((len(texts), dimension), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in _WORD.findall(text.lower()):
            if not token.isalnum():
                continue
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            out[row, index] += sign
        norm = np.linalg.norm(out[row])
        if norm:
            out[row] /= norm
    return out


class HashEmbedder:
    """Test double. Token count approximates WordPiece: one per word or symbol, plus one
    for each long word (long words usually split into several pieces)."""

    name = "hash-test-embedder"

    def __init__(self, dimension: int = config.EMBEDDING_DIM) -> None:
        self.dimension = dimension

    def count_tokens(self, text: str) -> int:
        words = _WORD.findall(text)
        return len(words) + sum(len(w) > 8 for w in words)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _hash_vectors(texts, self.dimension)


class TokenizerOnly(HashEmbedder):
    """Exact MiniLM token counts (no torch); similarity still lexical. For local checks only."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        super().__init__()
        from tokenizers import Tokenizer  # small, no torch

        self._tok = Tokenizer.from_pretrained(model_name)
        self.name = f"{model_name} (tokenizer only, lexical similarity)"

    def count_tokens(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)


class MiniLMEmbedder:
    """The production embedder. Loading takes a few seconds; build it once per process."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension
        self.dimension = int(get_dim())
        if self.dimension != config.EMBEDDING_DIM:
            raise ValueError(f"{model_name} gives {self.dimension} dimensions; the index needs {config.EMBEDDING_DIM}")
        self.name = model_name

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text, add_special_tokens=False, truncation=False,
                                         verbose=False)["input_ids"])

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False, batch_size=64)


@lru_cache(maxsize=1)
def default_embedder() -> Embedder:
    """Best available embedder: real model, else exact tokenizer, else the hash stand-in.

    Holds no secrets, so caching it for the whole process is safe.
    """
    try:
        return MiniLMEmbedder()
    except Exception as exc:  # noqa: BLE001 - torch or the model may be unavailable locally
        log.info("MiniLM model unavailable (%s); trying tokenizer-only mode", type(exc).__name__)
    try:
        return TokenizerOnly()
    except Exception as exc:  # noqa: BLE001
        log.info("Tokenizer unavailable (%s); using the hash stand-in", type(exc).__name__)
        return HashEmbedder()
