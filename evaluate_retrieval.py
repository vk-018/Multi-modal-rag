import json

from pathlib import Path
from collections import defaultdict
from time import perf_counter

from src.core.config import config

from src.vectorstore import (
    QdrantStore,
    qdrant_session
)

from src.retrieval import (
    DenseRetriever,
    SparseRetriever,
    HybridRetriever,
    Reranker
)

from src.evaluation.retrieval_metrics import (
    evaluate_retrieval
)


TOP_K = 5

dataset_path = Path(
    "data/evaluation_dataset.json"
)

dataset = json.loads(
    dataset_path.read_text(encoding="utf-8")
)

dataset = dataset["retrieval_results"]

dataset = [
    item
    for item in dataset
    if item.get("answerable", True)
    and item.get("modality", "text") == "text"
    and item["relevant_sources"]
]

if not dataset:
    raise ValueError("Evaluation dataset is empty")


with qdrant_session(
    mode=config.QDRANT_MODE
) as client:

    store = QdrantStore(
        client=client,
        mode=config.QDRANT_MODE
    )

    store.ensure_collections()

    dense = DenseRetriever(store)

    sparse = SparseRetriever(store)

    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=sparse
    )

    reranker = Reranker()

    # Combine hybrid retrieval with reranking.
    def retrieve_with_reranking(query):

        candidates = hybrid.retrieve(
            query=query,
            top_k=TOP_K * 2
        )

        return reranker.rerank(
            query=query,
            results=candidates,
            top_k=TOP_K
        )

    retrievers = {
        "Dense": lambda query: dense.retrieve(
            query=query,
            top_k=TOP_K
        ),

        "BM25": lambda query: sparse.retrieve(
            query=query,
            top_k=TOP_K
        ),

        "Hybrid": lambda query: hybrid.retrieve(
            query=query,
            top_k=TOP_K
        ),

        "Hybrid + Reranking": retrieve_with_reranking
    }

    totals = defaultdict(
        lambda: defaultdict(float)
    )

    # Evaluate every retrieval technique
    # against the same questions.
    for item in dataset:

        query = item["query"]

        relevant_sources = item["relevant_sources"]

        print(f"\nEvaluating: {query}")

        for name, retrieve in retrievers.items():

            start_time = perf_counter()

            results = retrieve(query)

            latency = perf_counter() - start_time

            metrics = evaluate_retrieval(
                results=results,
                relevant_sources=relevant_sources,
                k=TOP_K
            )

            for metric, value in metrics.items():

                totals[name][metric] += value

            totals[name]["latency"] += latency

    # Calculate average metrics.
    count = len(dataset)

    summary = {}

    for name, metrics in totals.items():

        summary[name] = {
            metric: round(value / count, 4)
            for metric, value in metrics.items()
        }

    print("\n===== RETRIEVAL EVALUATION =====\n")

    print(
        f"{'Retriever':<22}"
        f"{'Prec@5':>10}"
        f"{'Recall@5':>10}"
        f"{'MRR@5':>10}"
        f"{'Hit@5':>10}"
        f"{'Time(s)':>10}"
    )

    for name, metrics in summary.items():

        print(
            f"{name:<22}"
            f"{metrics['precision']:>10.4f}"
            f"{metrics['recall']:>10.4f}"
            f"{metrics['reciprocal_rank']:>10.4f}"
            f"{metrics['hit_rate']:>10.4f}"
            f"{metrics['latency']:>10.4f}"
        )

    # Save evaluation results for documentation.
    output_path = Path(
        "data/retrieval_evaluation_results.json"
    )

    output_path.write_text(
        json.dumps(
            {
                "question_count": count,
                "top_k": TOP_K,
                "results": summary
            },
            indent=4
        ),
        encoding="utf-8"
    )

    print(f"\nResults saved to {output_path}")