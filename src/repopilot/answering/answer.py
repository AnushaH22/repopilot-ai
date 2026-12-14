import re
from collections.abc import Sequence
from dataclasses import dataclass

from repopilot.answering.llm import LanguageModel
from repopilot.answering.prompt import (
    DEFAULT_MAX_CONTEXT_CHARS,
    NOT_FOUND_ANSWER,
    Source,
    build_prompt,
)
from repopilot.embedding.store import VectorHit

# Finds anything inside square brackets, then each part is checked separately.
BRACKET_PATTERN = re.compile(r"\[([^\[\]\n]+)\]")
CITATION_PATTERN = re.compile(r"^.+:\d+-\d+$")

Citations = tuple[str, ...]


@dataclass(frozen=True)
class Answer:
    """A written answer plus a check of its citations."""

    text: str
    sources: tuple[Source, ...]
    cited: tuple[Source, ...]
    unknown_citations: Citations

    @property
    def found(self) -> bool:
        """False when the model said the answer is not in the code."""

        return not self.text.strip().startswith(NOT_FOUND_ANSWER)

    @property
    def has_citations(self) -> bool:
        return bool(self.cited) or bool(self.unknown_citations)

    @property
    def is_grounded(self) -> bool:
        """True when the model found an answer and every citation is real."""

        return self.found and bool(self.cited) and not self.unknown_citations


def find_citations(text: str) -> Citations:
    """Citations like [src/app.py:10-20] in the text, without duplicates."""

    found: list[str] = []

    for match in BRACKET_PATTERN.finditer(text):
        for part in re.split(r"[;,]", match.group(1)):
            citation = part.strip().strip("`").strip().replace("\\", "/")

            if CITATION_PATTERN.match(citation) and citation not in found:
                found.append(citation)

    return tuple(found)


def answer_question(
    question: str,
    hits: Sequence[VectorHit],
    model: LanguageModel,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> Answer:
    """Ask the model, then check its citations against the code it was given."""

    prompt = build_prompt(question, hits, max_context_chars)
    text = model.generate(prompt.system, prompt.user)

    by_citation = {source.citation: source for source in prompt.sources}
    cited: list[Source] = []
    unknown: list[str] = []

    for citation in find_citations(text):
        source = by_citation.get(citation)

        if source is None:
            unknown.append(citation)
        else:
            cited.append(source)

    return Answer(
        text=text,
        sources=prompt.sources,
        cited=tuple(cited),
        unknown_citations=tuple(unknown),
    )
