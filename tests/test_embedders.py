import math
import sys

import pytest

from repopilot.embedding.embedders import (
    FastEmbedEmbedder,
    HashingEmbedder,
    cosine_similarity,
    get_embedder,
    tokenize,
)


def length(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def test_tokenize_splits_code_identifiers() -> None:
    assert tokenize("save_session SecureCookie HTTPServer v2") == [
        "save",
        "session",
        "secure",
        "cookie",
        "http",
        "server",
        "v",
        "2",
    ]


def test_hash_embedder_dimension_and_unit_length() -> None:
    embedder = HashingEmbedder(dimension=64)
    vectors = embedder.embed(["def save_session(): pass", "class Config: pass"])

    assert len(vectors) == 2
    assert all(len(vector) == 64 for vector in vectors)
    assert all(math.isclose(length(vector), 1.0) for vector in vectors)


def test_hash_embedder_is_deterministic() -> None:
    first = HashingEmbedder().embed(["load config from file"])
    second = HashingEmbedder().embed(["load config from file"])

    assert first == second


def test_similar_texts_score_higher() -> None:
    embedder = HashingEmbedder()
    query, related, unrelated = embedder.embed(
        [
            "how is the session saved",
            "def save_session(self, session): ...",
            "def render_template(name): ...",
        ]
    )

    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)


def test_empty_text_gives_zero_vector() -> None:
    vector = HashingEmbedder(dimension=8).embed([""])[0]

    assert vector == [0.0] * 8
    assert cosine_similarity(vector, vector) == 0.0


def test_empty_input_list() -> None:
    assert HashingEmbedder().embed([]) == []


def test_invalid_dimension() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dimension=0)


def test_cosine_similarity_dimension_mismatch() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0])


def test_get_embedder() -> None:
    assert get_embedder("hash").name == "hash"

    with pytest.raises(ValueError, match="Unknown embedder"):
        get_embedder("nope")


def test_fastembed_missing_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pretend fastembed is not installed.
    monkeypatch.setitem(sys.modules, "fastembed", None)

    with pytest.raises(RuntimeError, match="pip install fastembed"):
        FastEmbedEmbedder()


def test_stem_matches_word_forms() -> None:
    from repopilot.embedding.embedders import stem

    assert stem("save") == stem("saved") == stem("saves") == stem("saving")
    assert stem("load") == stem("loaded") == stem("loading") == stem("loads")
    assert stem("file") == stem("files")
    assert stem("class") == stem("classes")
    assert stem("cookie") == stem("cookies")
    assert stem("session") == "session"
    assert stem("is") == "is"


def test_word_forms_score_as_similar() -> None:
    embedder = HashingEmbedder()
    query, code = embedder.embed(
        ["how is the session saved", "def save_session(): ..."]
    )

    assert cosine_similarity(query, code) > 0.4
