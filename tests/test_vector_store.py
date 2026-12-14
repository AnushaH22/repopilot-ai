import math
from pathlib import Path

import pytest

from repopilot.chunking.models import CodeChunk
from repopilot.embedding.embedders import HashingEmbedder
from repopilot.embedding.store import VectorStore, pack_vector, unpack_vector


def make_chunk(name: str, code: str, line: int = 1) -> CodeChunk:
    return CodeChunk(
        chunk_id=f"id-{name}",
        file_path=Path("pkg") / "mod.py",
        kind="function",
        name=name,
        start_line=line,
        end_line=line + 1,
        code=code,
    )


CHUNKS = [
    make_chunk("save_session", "def save_session(session): write cookie", 1),
    make_chunk("render_template", "def render_template(name): load html", 10),
    make_chunk("load_config", "def load_config(path): read config file", 20),
]


@pytest.fixture
def store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "vectors.db")


def save_sample(store: VectorStore, repo: Path) -> HashingEmbedder:
    embedder = HashingEmbedder()
    vectors = embedder.embed([chunk.code for chunk in CHUNKS])
    store.save(repo, embedder.name, CHUNKS, vectors)
    return embedder


def test_pack_and_unpack_vector() -> None:
    restored = unpack_vector(pack_vector([0.5, -1.25, 0.0]))

    assert restored == [0.5, -1.25, 0.0]


def test_save_and_info(store: VectorStore, tmp_path: Path) -> None:
    save_sample(store, tmp_path)
    info = store.info(tmp_path)

    assert info is not None
    assert info.embedder == "hash"
    assert info.dimension == 256
    assert info.chunk_count == 3


def test_info_missing_repository(store: VectorStore, tmp_path: Path) -> None:
    assert store.info(tmp_path / "never-embedded") is None
    assert store.search(tmp_path / "never-embedded", [1.0]) == []


def test_search_finds_best_match(store: VectorStore, tmp_path: Path) -> None:
    embedder = save_sample(store, tmp_path)
    query = embedder.embed(["how is the session saved"])[0]

    hits = store.search(tmp_path, query, top_k=2)

    assert len(hits) == 2
    assert hits[0].name == "save_session"
    assert hits[0].score >= hits[1].score
    assert hits[0].file_path == Path("pkg/mod.py")
    assert (hits[0].start_line, hits[0].end_line) == (1, 2)


def test_scores_survive_storage(store: VectorStore, tmp_path: Path) -> None:
    embedder = save_sample(store, tmp_path)
    query = embedder.embed([CHUNKS[2].code])[0]

    best = store.search(tmp_path, query, top_k=1)[0]

    assert best.name == "load_config"
    assert math.isclose(best.score, 1.0, abs_tol=1e-5)


def test_save_replaces_old_vectors(store: VectorStore, tmp_path: Path) -> None:
    save_sample(store, tmp_path)
    embedder = HashingEmbedder()
    store.save(tmp_path, "hash", CHUNKS[:1], embedder.embed([CHUNKS[0].code]))

    info = store.info(tmp_path)
    hits = store.search(tmp_path, embedder.embed(["anything"])[0], top_k=10)

    assert info is not None and info.chunk_count == 1
    assert [hit.name for hit in hits] == ["save_session"]


def test_repositories_are_isolated(store: VectorStore, tmp_path: Path) -> None:
    repo_a = tmp_path / "a"
    repo_b = tmp_path / "b"
    embedder = save_sample(store, repo_a)
    store.save(repo_b, "hash", CHUNKS[1:2], embedder.embed([CHUNKS[1].code]))

    hits = store.search(repo_b, embedder.embed(["session"])[0], top_k=10)

    assert [hit.name for hit in hits] == ["render_template"]


def test_dimension_mismatch_is_clear(store: VectorStore, tmp_path: Path) -> None:
    save_sample(store, tmp_path)

    with pytest.raises(ValueError, match="Use the same embedder"):
        store.search(tmp_path, [1.0, 0.0], top_k=1)


def test_invalid_arguments(store: VectorStore, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        store.save(tmp_path, "hash", CHUNKS, [[1.0]])

    with pytest.raises(ValueError):
        store.save(tmp_path, "hash", CHUNKS[:2], [[1.0], [1.0, 2.0]])

    with pytest.raises(ValueError):
        store.search(tmp_path, [1.0], top_k=0)


def test_data_persists_across_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "vectors.db"
    save_sample(VectorStore(db_path), tmp_path)

    info = VectorStore(db_path).info(tmp_path)

    assert info is not None and info.chunk_count == 3


def test_is_test_file() -> None:
    from repopilot.embedding.store import is_test_file

    assert is_test_file(Path("tests/test_config.py"))
    assert is_test_file(Path("tests/helpers.py"))
    assert is_test_file(Path("pkg/test_app.py"))
    assert is_test_file(Path("pkg/app_test.py"))
    assert is_test_file(Path("conftest.py"))
    assert not is_test_file(Path("src/flask/config.py"))
    assert not is_test_file(Path("src/flask/testing.py"))


def test_search_can_exclude_tests(store: VectorStore, tmp_path: Path) -> None:
    embedder = HashingEmbedder()
    chunks = [
        CodeChunk(
            "a",
            Path("tests/test_config.py"),
            "function",
            "test_load",
            1,
            2,
            "def test_load(): load config",
        ),
        CodeChunk(
            "b",
            Path("src/config.py"),
            "function",
            "load_config",
            1,
            2,
            "def load_config(): load config",
        ),
    ]
    store.save(tmp_path, "hash", chunks, embedder.embed([c.code for c in chunks]))
    query = embedder.embed(["load config"])[0]

    all_names = [hit.name for hit in store.search(tmp_path, query, top_k=5)]
    no_tests = store.search(tmp_path, query, top_k=5, exclude_tests=True)

    assert "test_load" in all_names
    assert [hit.name for hit in no_tests] == ["load_config"]
