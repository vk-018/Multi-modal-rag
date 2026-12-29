import re

from src.vectorstore.search_result import SearchResult


def extract_citations(answer: str) -> list[str]:
    """
    Extract unique citation identifiers from
    the generated answer in appearance order.
    """

    citation_ids = re.findall(
        r"\[(S\d+)\]",
        answer
    )

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(citation_ids))


def resolve_citations(
    answer: str,
    sources: dict[str, SearchResult]
) -> tuple[list[dict], list[str]]:
    """
    Resolve citation identifiers into source metadata.

    Return valid citations and invalid identifiers.
    """

    citation_ids = extract_citations(answer)

    citations = []

    invalid_ids = []

    for source_id in citation_ids:

        result = sources.get(source_id)

        # Detect fabricated source identifiers.
        if result is None:

            invalid_ids.append(source_id)

            continue


        citation = {
            "id": source_id,
            "chunk_id": result.chunk_id,
            "source": result.source,
            "page": result.page,
            "modality": result.modality,
            "content_type": result.content_type,
            "content": result.content
        }

        # Include image information for visual citations.
        if result.modality == "image":

            citation["image_path"] = result.metadata.get(
                "image_path"
            )

        citations.append(citation)
       

    return citations, invalid_ids