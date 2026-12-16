import pytest

from rag import RAGPipeline
from rag.ingest import Chunk
from rag.pipeline import Answer
from rag.generator import ClaudeGenerator


def test_answers_with_a_citation(pipeline):
    a = pipeline.answer("How many days do I have to return an item?")
    assert not a.handoff
    assert "30 days" in a.answer
    assert a.citations[0].chunk_id == "returns-policy.md#return-window"
    assert "[1]" in a.answer


def test_answer_text_comes_from_the_docs(pipeline):
    a = pipeline.answer("Does the warranty cover water damage?")
    body = a.answer.rsplit("[", 1)[0]
    cited_text = " ".join(c.text for c in a.citations)
    for sentence in body.split(". "):
        assert sentence.strip(" .") in cited_text


@pytest.mark.parametrize("question", [
    "What's the weather in Paris tomorrow?",
    "asdkjh qwe zzz",
    "",
])
def test_hands_off_when_docs_do_not_answer(pipeline, question):
    a = pipeline.answer(question)
    assert a.handoff and not a.citations


@pytest.mark.parametrize("question", ["I want to talk to a real person", "There is a fraudulent charge on my card"])
def test_escalation_requests_go_to_a_person(pipeline, question):
    a = pipeline.answer(question)
    assert a.handoff and a.reason == "escalation_request"


def test_saved_index_loads_and_answers_the_same(pipeline):
    loaded = RAGPipeline.load(pipeline.settings)
    q = "How much is express shipping?"
    assert loaded.answer(q).answer == pipeline.answer(q).answer


class _FakeBlock:
    def __init__(self, text):
        self.type, self.text = "text", text


class _FakeResponse:
    def __init__(self, text, stop_reason="end_turn"):
        self.content, self.stop_reason = [_FakeBlock(text)], stop_reason


class _FakeClient:
    def __init__(self, text, stop_reason="end_turn"):
        self.response = _FakeResponse(text, stop_reason)
        outer = self

        class _Messages:
            def create(self, **kwargs):
                outer.kwargs = kwargs
                return outer.response

        class _Beta:
            messages = _Messages()

        self.beta = _Beta()


def test_claude_generator_keeps_citations(pipeline):
    hits = pipeline.retriever.search("How much is express shipping?")
    gen = ClaudeGenerator(client=_FakeClient("Express shipping costs $14.99 and takes 1 to 2 business days [2]."))
    draft = gen.generate("How much is express shipping?", hits)
    assert not draft.handoff and draft.used == [1] and draft.text.endswith("[1].")


@pytest.mark.parametrize("text,stop", [("HANDOFF", "end_turn"), ("Sure, it's free.", "end_turn"), ("", "refusal")])
def test_claude_generator_hands_off_when_unsure_or_uncited(pipeline, text, stop):
    hits = pipeline.retriever.search("Do you sell gift wrapping?")
    draft = ClaudeGenerator(client=_FakeClient(text, stop)).generate("Do you sell gift wrapping?", hits)
    assert draft.handoff
