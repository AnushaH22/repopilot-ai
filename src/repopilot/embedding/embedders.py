import hashlib
import importlib
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

Vector = list[float]

# Splits identifiers like "save_session" or "SecureCookie" into words.
WORD_PATTERN = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    """Anything that can turn texts into vectors."""

    name: str

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[Vector]: ...


def normalize(vector: Vector) -> Vector:
    """Scale a vector to length 1 (zero vectors stay zero)."""

    length = math.sqrt(sum(value * value for value in vector))

    if length == 0:
        return vector

    return [value / length for value in vector]


def cosine_similarity(left: Vector, right: Vector) -> float:
    """How similar two vectors are: 1.0 = same direction, 0.0 = unrelated."""

    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")

    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_length = math.sqrt(sum(a * a for a in left))
    right_length = math.sqrt(sum(b * b for b in right))

    if left_length == 0 or right_length == 0:
        return 0.0

    return dot / (left_length * right_length)


def stem(word: str) -> str:
    """Very simple stemmer so saved, saves, saving and save all match.

    Not perfect English, just consistent: the same root gives the same stem.
    """

    for suffix in ("ing", "ed", "es", "s"):
        if not word.endswith(suffix) or len(word) - len(suffix) < 3:
            continue
        if suffix == "s" and word.endswith("ss"):
            break
        word = word[: -len(suffix)]
        break

    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]

    return word


def tokenize(text: str) -> list[str]:
    """Lowercase words from text, with code identifiers split apart."""

    return [word.lower() for word in WORD_PATTERN.findall(text)]


class HashingEmbedder:
    """Fast, offline embedder based on word hashing.

    It has no real understanding of meaning, but texts that share words
    get similar vectors. Used for tests and when no model is available.
    """

    name = "hash"

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 1:
            raise ValueError("dimension must be at least 1")

        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_one(self, text: str) -> Vector:
        vector = [0.0] * self._dimension

        for word in tokenize(text):
            word = stem(word)
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        return normalize(vector)

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return [self.embed_one(text) for text in texts]


class FastEmbedEmbedder:
    """Real semantic embeddings using a local fastembed model.

    The model downloads on first use and is cached afterwards.
    """

    name = "fastembed"

    def __init__(self, model_name: str = DEFAULT_FASTEMBED_MODEL) -> None:
        try:
            fastembed = importlib.import_module("fastembed")
        except ImportError as error:
            raise RuntimeError(
                "fastembed is not installed. Run: python -m pip install fastembed"
            ) from error

        self.model_name = model_name
        self._model: Any = fastembed.TextEmbedding(model_name=model_name)
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = len(self.embed(["dimension check"])[0])

        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        vectors = [
            [float(value) for value in vector]
            for vector in self._model.embed(list(texts))
        ]

        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])

        return vectors


EMBEDDER_NAMES = ("hash", "fastembed")


def get_embedder(name: str) -> Embedder:
    """Create an embedder by name: 'hash' or 'fastembed'."""

    if name == "hash":
        return HashingEmbedder()

    if name == "fastembed":
        return FastEmbedEmbedder()

    raise ValueError(
        f"Unknown embedder '{name}'. Choose from: {', '.join(EMBEDDER_NAMES)}"
    )
