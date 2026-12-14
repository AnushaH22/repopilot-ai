from pathlib import Path

import pytest

from repopilot.answering.answer import answer_question, find_citations
from repopilot.answering.llm import FakeModel, LanguageModelError
from repopilot.answering.prompt import NOT_FOUND_ANSWER
from repopilot.embedding.store import VectorHit


def make_hit(
    name: str = "save_session",
    start: int = 10,
    end: int = 20,
    code: str = "def save_session(): pass",
    file: str = "src/app.py",
) -> VectorHit:
    return VectorHit(
        score=0.5,
        chunk_id=f"id-{name}",
        file_path=Path(file),
        kind="function",
        name=name,
        start_line=start,
        end_line=end,
        code=code,
    )


def test_find_citations_basic() -> None:
    text = "See [src/app.py:10-20] and [src/b.py:1-5]."

    assert find_citations(text) == ("src/app.py:10-20", "src/b.py:1-5")


def test_find_citations_ignores_other_brackets_and_duplicates() -> None:
    text = (
        "Use data[key] and x[1:5] and [1] here. "
        "Also [src/a.py:1-2, `src/b.py:3-4`] and again [src/a.py:1-2]."
    )

    assert find_citations(text) == ("src/a.py:1-2", "src/b.py:3-4")


def test_find_citations_accepts_windows_slashes() -> None:
    assert find_citations("[src\\app.py:1-2]") == ("src/app.py:1-2",)


def test_find_citations_in_text_without_any() -> None:
    assert find_citations("No citations here.") == ()


def test_grounded_answer() -> None:
    model = FakeModel(answer="It saves the session [src/app.py:10-20].")

    result = answer_question("how is it saved", [make_hit()], model)

    assert result.is_grounded
    assert result.found
    assert [s.name for s in result.cited] == ["save_session"]
    assert result.unknown_citations == ()


def test_unknown_citation_is_flagged() -> None:
    model = FakeModel(answer="See [src/app.py:10-20] and [src/other.py:99-120].")

    result = answer_question("question", [make_hit()], model)

    assert result.unknown_citations == ("src/other.py:99-120",)
    assert len(result.cited) == 1
    assert not result.is_grounded
    assert result.has_citations


def test_answer_without_citations_is_not_grounded() -> None:
    model = FakeModel(answer="It just works.")

    result = answer_question("question", [make_hit()], model)

    assert result.found
    assert not result.has_citations
    assert not result.is_grounded


def test_not_found_answer() -> None:
    model = FakeModel(answer=f"{NOT_FOUND_ANSWER} The excerpts are about sessions.")

    result = answer_question("question", [make_hit()], model)

    assert not result.found
    assert not result.is_grounded


def test_model_receives_question_and_citations() -> None:
    model = FakeModel(answer="ok")

    answer_question("how is it saved", [make_hit()], model)
    system, user = model.calls[0]

    assert "Question: how is it saved" in user
    assert 'cite="src/app.py:10-20"' in user
    assert "ONLY the code excerpts" in system


def test_citation_of_chunk_that_did_not_fit_is_unknown() -> None:
    hits = [
        make_hit("first", 1, 5, code="a = 1\n" * 50),
        make_hit("second", 7, 9, code="b = 2\n" * 400),
    ]
    model = FakeModel(answer="Both matter [src/app.py:1-5] [src/app.py:7-9].")

    result = answer_question("question", hits, model, max_context_chars=500)

    assert [s.name for s in result.sources] == ["first"]
    assert result.unknown_citations == ("src/app.py:7-9",)


def test_model_errors_pass_through() -> None:
    class BrokenModel:
        name = "broken"

        def generate(self, system: str, user: str) -> str:
            raise LanguageModelError("server is down")

    with pytest.raises(LanguageModelError, match="server is down"):
        answer_question("question", [make_hit()], BrokenModel())


def test_empty_hits_are_rejected() -> None:
    with pytest.raises(ValueError, match="code chunk"):
        answer_question("question", [], FakeModel())
