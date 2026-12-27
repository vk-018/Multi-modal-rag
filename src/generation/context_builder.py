from src.vectorstore.search_result import SearchResult


def build_context(
    results: list[SearchResult]
) -> tuple[str, dict[str, SearchResult]]:
    """
    Convert retrieved text chunks into formatted
    context with source identifiers.
    """

    context_parts = []

    sources = {}

    for index, result in enumerate(
        results,
        start=1
    ):

        # Assign a short citation identifier.
        source_id = f"S{index}"

        # Preserve the original result for citations.
        sources[source_id] = result

        source = result.source or "Unknown"

        page = (
            result.page
            if result.page is not None
            else "Unknown"
        )

        # Format the retrieved evidence.
        context_parts.append(
            f"[{source_id}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content:\n{result.content}"
        )

    context = "\n\n".join(context_parts)

    return context, sources