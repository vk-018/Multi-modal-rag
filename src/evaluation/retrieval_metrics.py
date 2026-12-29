from src.vectorstore.search_result import SearchResult


def evaluate_retrieval(
    results: list[SearchResult],
    relevant_sources: list[dict],
    k: int = 5
) -> dict[str, float]:
    """
    Calculate retrieval metrics using
    document and page-level relevance.
    """

    if k <= 0:
        raise ValueError("K must be positive")

    # Convert ground truth into unique source-page pairs.
    relevant = {
        (item["source"], item["page"])
        for item in relevant_sources
    }

    if not relevant:
        raise ValueError(
            "Ground truth cannot be empty"
        )

    retrieved = [
        (result.source, result.page)
        for result in results[:k]
    ]

    # Count unique relevant pages retrieved.
    matched = set(retrieved) & relevant

    precision = len(matched) / k

    recall = len(matched) / len(relevant)

    reciprocal_rank = 0.0

    # Find the first relevant result.
    for rank, source in enumerate(
        retrieved,
        start=1
    ):

        if source in relevant:

            reciprocal_rank = 1 / rank

            break

    hit_rate = float(bool(matched))

    return {
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit_rate": hit_rate
    }