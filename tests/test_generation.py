from unittest.mock import MagicMock

from src.vectorstore.search_result import SearchResult

from src.pipeline.retrieval_pipeline import RetrievalResult

from src.pipeline.rag_pipeline import (
    RAGPipeline,
    INSUFFICIENT_CONTEXT
)

from src.generation.context_builder import build_context

from src.generation.citations import resolve_citations

from src.pipeline.conversational_pipeline import (
    ConversationalPipeline
)

from src.pipeline.rag_pipeline import RAGResult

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

    context, sources, image_paths = build_context(
        [result]
    )

    assert "[S1]" in context

    assert result.content in context

    assert sources["S1"] == result

    assert image_paths == []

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


def test_multimodal_generation(tmp_path):

    from PIL import Image

    # Create an actual temporary image.
    image_path = tmp_path / "diagram.png"

    Image.new(
        "RGB",
        (100, 100),
        color="white"
    ).save(image_path)

    image_result = SearchResult(
        chunk_id="image_001",
        content="",
        score=0.8,
        metadata={
            "source": "sample.pdf",
            "page": 2,
            "content_type": "image",
            "image_path": str(image_path)
        },
        modality="image",
        model_name="test-model"
    )

    retrieval = MagicMock()

    llm = MagicMock()

    retrieval.retrieve.return_value = RetrievalResult(
        query="Describe the image",
        text_results=[],
        image_results=[image_result]
    )

    llm.generate.return_value = (
        "The image has a white background [S1]."
    )

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval,
        llm=llm
    )

    result = pipeline.query("Describe the image")

    assert len(result.citations) == 1

    assert result.citations[0]["modality"] == "image"

    assert result.citations[0]["image_path"] == str(
        image_path
    )

    assert llm.generate.call_args.kwargs[
        "image_paths"
    ] == [str(image_path)]



def test_missing_image(tmp_path):

    image_result = SearchResult(
        chunk_id="image_002",
        content="",
        score=0.8,
        metadata={
            "source": "sample.pdf",
            "page": 3,
            "content_type": "image",
            "image_path": str(
                tmp_path / "missing.png"
            )
        },
        modality="image",
        model_name="test-model"
    )

    context, sources, image_paths = build_context(
        results=[],
        image_results=[image_result]
    )

    assert context == ""

    assert sources == {}

    assert image_paths == []

def create_mock_rag():

    rag = MagicMock()

    rag.query.return_value = RAGResult(
        query="Sample query",
        answer="Sample answer [S1].",
        citations=[],
        invalid_citations=[],
        duration_seconds=0.1
    )

    return rag


def test_first_conversation_query():

    rag = create_mock_rag()

    chat = ConversationalPipeline(rag)

    chat.query("What is machine learning?")

    rag.llm.generate.assert_not_called()

    rag.query.assert_called_once_with(
        query="What is machine learning?",
        top_k=5,
        filters=None,
        image_top_k=3
    )

    assert len(chat.history) == 1


def test_follow_up_query():

    rag = create_mock_rag()

    chat = ConversationalPipeline(rag)

    chat.query("What is supervised learning?")

    rag.llm.generate.return_value = (
        "What are the disadvantages of "
        "supervised learning?"
    )

    result = chat.query(
        "What are its disadvantages?"
    )

    rag.llm.generate.assert_called_once()

    rag.query.assert_called_with(
        query=(
            "What are the disadvantages of "
            "supervised learning?"
        ),
        top_k=5,
        filters=None,
        image_top_k=3
    )

    assert result.query == (
        "What are its disadvantages?"
    )

    assert len(chat.history) == 2


def test_conversation_memory():

    rag = create_mock_rag()

    chat = ConversationalPipeline(
        rag,
        max_history=2
    )

    rag.llm.generate.return_value = "Rewritten query"

    chat.query("Question 1")
    chat.query("Question 2")
    chat.query("Question 3")

    assert len(chat.history) == 2

    assert chat.history[0]["question"] == (
        "Question 2"
    )

    chat.clear_history()

    assert len(chat.history) == 0


