from pathlib import Path

from src.core.logger import logger

from src.vectorstore.search_result import SearchResult


def build_context(
    results: list[SearchResult],
    image_results: list[SearchResult] | None = None
) -> tuple[
    str,
    dict[str, SearchResult],
    list[str]
]:
    """
    Construct multimodal context containing
    text evidence and image references.
    """

    context_parts = []

    sources = {}

    image_paths = []

    # Combine text and image retrieval results.
    all_results = results + (image_results or [])

    for result in all_results:

        source = result.source or "Unknown"

        page = (
            result.page
            if result.page is not None
            else "Unknown"
        )

        # Validate image availability before
        # assigning a citation identifier.
        if result.modality == "image":

            image_path = result.metadata.get(
                "image_path"
            )

            if (
                not image_path
                or not Path(image_path).is_file()
            ):

                logger.warning(
                    "context_image_missing",
                    chunk_id=result.chunk_id,
                    image_path=image_path
                )

                continue

        # Assign unique IDs across both modalities.
        source_id = f"S{len(sources) + 1}"

        sources[source_id] = result

        if result.modality == "image":

            image_paths.append(str(image_path))

            context_parts.append(
                f"[{source_id}]\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content type: Image\n"
                f"Attached image number: "
                f"{len(image_paths)}"
            )

        else:

            context_parts.append(
                f"[{source_id}]\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content type: {result.content_type}\n"
                f"Content:\n{result.content}"
            )

    context = "\n\n".join(context_parts)

    return context, sources, image_paths