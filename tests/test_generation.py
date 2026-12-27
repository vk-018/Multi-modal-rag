from unittest.mock import MagicMock

from src.vectorstore.search_result import SearchResult

from src.pipeline.retrieval_pipeline import RetrievalResult

from src.pipeline.rag_pipeline import (
    RAGPipeline,
    INSUFFICIENT_CONTEXT
)

from src.generation.context_builder import build_context

from src.generation.citations import resolve_citations


def create_result():

    return SearchResult(
        chunk_id="chunk_001",
        content="Machine learning uses data.",
        score=0.9,
        metadata={
            "source": "sample.pdf",
            "page": 1,
            "content_type": "text"
        },
        modality="text",
        model_name="test-model"
    )

def test_context_builder():

    result = create_result()

    context, sources = build_context([result])

    assert "[S1]" in context

    assert result.content in context

    assert sources["S1"] == result

def test_citation_resolution():

    result = create_result()

    answer = "Machine learning uses data [S1] [S1] [S99]."

    citations, invalid_ids = resolve_citations(
        answer=answer,
        sources={"S1": result}
    )

    assert len(citations) == 1

    assert citations[0]["id"] == "S1"

    assert citations[0]["source"] == "sample.pdf"

    assert invalid_ids == ["S99"]


def test_rag_pipeline():

    retrieval = MagicMock()

    llm = MagicMock()

    retrieval.retrieve.return_value = RetrievalResult(
        query="What is ML?",
        text_results=[create_result()],
        image_results=[]
    )

    llm.generate.return_value = (
        "Machine learning uses data [S1]."
    )

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval,
        llm=llm
    )

    result = pipeline.query("What is ML?")

    assert result.answer == (
        "Machine learning uses data [S1]."
    )

    assert len(result.citations) == 1

    assert result.invalid_citations == []

    llm.generate.assert_called_once()


def test_empty_context():

    retrieval = MagicMock()

    llm = MagicMock()

    retrieval.retrieve.return_value = RetrievalResult(
        query="Sample question",
        text_results=[],
        image_results=[]
    )

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval,
        llm=llm
    )

    result = pipeline.query("Sample question")

    assert result.answer == INSUFFICIENT_CONTEXT

    assert result.citations == []

    llm.generate.assert_not_called()


def test_invalid_citations():

    retrieval = MagicMock()

    llm = MagicMock()

    retrieval.retrieve.return_value = RetrievalResult(
        query="Sample question",
        text_results=[create_result()],
        image_results=[]
    )

    llm.generate.return_value = (
        "Machine learning uses data [S99]."
    )

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval,
        llm=llm
    )

    result = pipeline.query("Sample question")

    assert result.invalid_citations == ["S99"]

    assert result.citations == []

    assert result.answer.startswith(
        "Unable to generate"
    )