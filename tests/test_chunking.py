from langchain_core.documents import Document

from src.chunking.fixed_size_chunker import (
    fixed_size_chunking
)


def test_fixed_size_chunking():

    documents = [
        Document(
            page_content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            metadata={"source": "sample.pdf", "page": 1}
        )
    ]

    chunks = fixed_size_chunking(
        documents,
        chunk_size=10,
        chunk_overlap=2
    )

    assert len(chunks) == 3

    assert chunks[0].page_content == "ABCDEFGHIJ"
    assert chunks[1].page_content == "IJKLMNOPQR"
    assert chunks[2].page_content == "QRSTUVWXYZ"

    assert chunks[0].metadata["source"] == "sample.pdf"
    assert chunks[0].metadata["page"] == 1
    assert chunks[1].metadata["chunk_index"] == 1


from src.chunking.recursive_chunker import (
    recursive_chunking
)


def test_recursive_chunking():

    documents = [
        Document(
            page_content=(
                "Artificial intelligence enables learning.\n\n"
                "Machine learning is a subset of AI.\n\n"
                "Deep learning uses neural networks."
            ),
            metadata={
                "source": "sample.pdf",
                "page": 1
            }
        )
    ]

    chunks = recursive_chunking(
        documents,
        chunk_size=50,
        chunk_overlap=0
    )

    assert len(chunks) == 3

    for index, chunk in enumerate(chunks):

        assert len(chunk.page_content) <= 50

        assert chunk.metadata["source"] == "sample.pdf"

        assert chunk.metadata["page"] == 1

        assert chunk.metadata["chunk_index"] == index

        assert (
            chunk.metadata["chunking_strategy"]
            == "recursive"
        )

        start = chunk.metadata["chunk_start"]
        end = chunk.metadata["chunk_end"]

        assert start >= 0

        assert (
            documents[0].page_content[start:end]
            == chunk.page_content
        )


def test_recursive_chunking_empty_document():

    documents = [
        Document(page_content="   ")
    ]

    assert recursive_chunking(documents) == []


from src.chunking.token_chunker import (
    token_chunking,
    get_tokenizer
)


def test_token_chunking():

    text = "Machine learning is useful. " * 100

    documents = [
        Document(
            page_content=text,
            metadata={
                "source": "sample.pdf",
                "page": 1
            }
        )
    ]

    chunks = token_chunking(
        documents,
        chunk_size=50,
        chunk_overlap=10
    )

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):

        assert chunk.metadata["token_count"] <= 50

        assert chunk.metadata["source"] == "sample.pdf"

        assert chunk.metadata["page"] == 1

        assert chunk.metadata["chunk_index"] == index

        assert chunk.metadata["chunking_strategy"] == "token"

        start = chunk.metadata["chunk_start"]
        end = chunk.metadata["chunk_end"]

        assert text[start:end] == chunk.page_content


def test_token_overlap():

    documents = [
        Document(
            page_content="Machine learning is useful. " * 100
        )
    ]

    chunks = token_chunking(
        documents,
        chunk_size=50,
        chunk_overlap=10
    )

    for previous, current in zip(chunks, chunks[1:]):

        overlap = (
            previous.metadata["token_end"]
            - current.metadata["token_start"]
        )

        assert overlap == 10


def test_tokenizer_cache():

    first = get_tokenizer()
    second = get_tokenizer()

    assert first is second


def test_token_chunking_empty_document():

    documents = [
        Document(page_content="   ")
    ]

    assert token_chunking(documents) == []


from src.chunking.token_recursive_chunker import (
    token_recursive_chunking
)


def test_token_recursive_chunking():

    text = (
        "Artificial intelligence enables machines "
        "to perform intelligent tasks.\n\n"
        "Machine learning allows systems to learn "
        "from historical data.\n\n"
        "Deep learning uses multilayer neural "
        "networks to identify complex patterns.\n\n"
    ) * 20

    documents = [
        Document(
            page_content=text,
            metadata={
                "source": "sample.pdf",
                "page": 1
            }
        )
    ]

    chunks = token_recursive_chunking(
        documents,
        chunk_size=50,
        chunk_overlap=10
    )

    tokenizer = get_tokenizer()

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):

        actual_token_count = len(
            tokenizer.encode(
                chunk.page_content,
                add_special_tokens=False
            )
        )

        assert actual_token_count <= 50

        assert (
            chunk.metadata["token_count"]
            == actual_token_count
        )

        assert chunk.metadata["source"] == "sample.pdf"

        assert chunk.metadata["page"] == 1

        assert chunk.metadata["chunk_index"] == index

        assert (
            chunk.metadata["chunking_strategy"]
            == "token_recursive"
        )


def test_token_recursive_empty_document():

    documents = [
        Document(page_content="   ")
    ]

    assert token_recursive_chunking(documents) == []


def test_token_recursive_short_document():

    text = "Machine learning is useful."

    documents = [
        Document(page_content=text)
    ]

    chunks = token_recursive_chunking(
        documents,
        chunk_size=200,
        chunk_overlap=30
    )

    assert len(chunks) == 1

    assert chunks[0].page_content == text


def test_token_recursive_invalid_overlap():

    import pytest

    with pytest.raises(ValueError):

        token_recursive_chunking(
            [],
            chunk_size=50,
            chunk_overlap=60
        )

from src.chunking.table_chunker import table_chunking


def test_table_chunking():

    header = (
        "| Name | Salary |\n"
        "|------|--------|"
    )

    rows = [
        f"| Employee {i} | {i * 1000} |"
        for i in range(1, 21)
    ]

    text = "\n".join([header, *rows])

    documents = [
        Document(
            page_content=text,
            metadata={
                "source": "sample.pdf",
                "page": 1,
                "content_type": "table"
            }
        )
    ]

    chunks = table_chunking(
        documents,
        chunk_size=60
    )

    assert len(chunks) > 1

    tokenizer = get_tokenizer()
    recovered_rows = []

    for index, chunk in enumerate(chunks):

        assert chunk.page_content.startswith(header)

        assert chunk.metadata["chunk_index"] == index

        assert chunk.metadata["content_type"] == "table"

        assert chunk.metadata["page"] == 1

        assert chunk.metadata["source"] == "sample.pdf"

        actual_tokens = len(
            tokenizer.encode(
                chunk.page_content,
                add_special_tokens=False
            )
        )

        assert actual_tokens <= 60

        assert (
            chunk.metadata["token_count"]
            == actual_tokens
        )

        recovered_rows.extend(
            chunk.page_content.splitlines()[2:]
        )

    # Verify no data rows were lost or duplicated.
    assert recovered_rows == rows


def test_small_table_chunking():

    text = (
        "| Name | Age |\n"
        "|------|-----|\n"
        "| Rahul | 25 |"
    )

    documents = [
        Document(page_content=text)
    ]

    chunks = table_chunking(
        documents,
        chunk_size=200
    )

    assert len(chunks) == 1

    assert chunks[0].page_content == text


def test_table_token_fallback():
    from src.chunking.document_chunker import chunk_documents
    from src.core.config import config

    long_cell = "word " * (config.CHUNK_SIZE + 10)
    for header, row in [(long_cell, "end"), ("title", long_cell)]:
        doc = Document(
            page_content=f"| {header} |\n|---|\n| {row} |",
            metadata={"content_type": "table", "page": 3},
        )
        chunks = chunk_documents([doc])
        assert len(chunks) > 1
        assert chunks[-1].page_content.endswith("|")
        for chunk in chunks:
            assert chunk.metadata["content_type"] == "table"
            assert chunk.metadata["page"] == 3
            assert chunk.metadata["chunking_strategy"] == "token"
            assert chunk.metadata["token_count"] <= config.CHUNK_SIZE


def test_oversized_table_row():

    import pytest

    text = (
        "| Description |\n"
        "|-------------|\n"
        "| " + "machine learning " * 100 + " |"
    )

    with pytest.raises(ValueError):

        table_chunking(
            [Document(page_content=text)],
            chunk_size=50
        )

from src.chunking.image_chunker import image_chunking


def test_image_chunking():

    documents = [
        Document(
            page_content="",
            metadata={
                "source": "sample.pdf",
                "page": 2,
                "content_type": "image",
                "image_path": "storage/images/sample.png",
                "width": 800,
                "height": 600
            }
        )
    ]

    chunks = image_chunking(documents)

    assert len(chunks) == 1

    assert chunks[0].metadata["content_type"] == "image"

    assert chunks[0].metadata["is_multimodal"] is True

    assert chunks[0].metadata["chunk_index"] == 0

    assert chunks[0].metadata["width"] == 800

    assert chunks[0].metadata["height"] == 600

    assert (
        chunks[0].metadata["image_path"]
        == documents[0].metadata["image_path"]
    )

    # Verify the original document was not modified.
    assert "chunk_index" not in documents[0].metadata


def test_empty_image_documents():

    assert image_chunking([]) == []