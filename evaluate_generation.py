import json

from pathlib import Path
from collections import defaultdict

from src.core.config import config

from src.vectorstore import (
    QdrantStore,
    qdrant_session
)

from src.pipeline import (
    RetrievalPipeline,
    RAGPipeline
)

from src.pipeline.rag_pipeline import (
    INSUFFICIENT_CONTEXT
)

from src.evaluation.generation_evaluator import (
    GenerationEvaluator,
    METRIC_NAMES
)


dataset = json.loads(
    Path(
        "data/evaluation_dataset.json"
    ).read_text(encoding="utf-8")
)

if not dataset:

    raise ValueError("Evaluation dataset is empty")

dataset = dataset["generation_results"]

with qdrant_session(
    mode=config.QDRANT_MODE
) as client:

    store = QdrantStore(
        client=client,
        mode=config.QDRANT_MODE
    )

    store.ensure_collections()

    retrieval = RetrievalPipeline(store)

    rag = RAGPipeline(
        retrieval_pipeline=retrieval
    )

    evaluator = GenerationEvaluator(
        llm=rag.llm
    )

    records = []

    totals = defaultdict(float)

    evaluated_count = 0

    answerable_count = 0

    unanswerable_count = 0

    correct_abstentions = 0

    false_abstentions = 0

    total_latency = 0.0

    evaluation_errors = 0

    for index, item in enumerate(
        dataset,
        start=1
    ):

        query = item["query"]

        answerable = item["answerable"]

        print(
            f"\n[{index}/{len(dataset)}] {query}"
        )

        # Evaluate the actual multimodal pipeline.
        result = rag.query(query)

        total_latency += result.duration_seconds

        abstained = (
            result.answer == INSUFFICIENT_CONTEXT
        )

        record = {
            "query": query,
            "modality": item.get("modality", "text"),
            "answerable": answerable,
            "answer": result.answer,
            "reference_answer": item["reference_answer"],
            "abstained": abstained,
            "duration_seconds": result.duration_seconds
        }

        if not answerable:

            unanswerable_count += 1

            correct_abstentions += int(abstained)

        else:

            answerable_count += 1

            false_abstentions += int(abstained)

            try:

                # An abstention is a failed answer
                # when the question is answerable.
                if abstained or not result.citations:

                    scores = {
                        metric: 0.0
                        for metric in METRIC_NAMES
                    }

                    scores["reason"] = (
                        "No usable cited answer generated."
                    )

                else:

                    scores = evaluator.evaluate(
                        result=result,
                        reference_answer=(
                            item["reference_answer"]
                        )
                    )

                for metric in METRIC_NAMES:

                    totals[metric] += scores[metric]

                evaluated_count += 1

                record["scores"] = scores

                print(scores)

            except (ValueError, RuntimeError) as error:

                evaluation_errors += 1

                record["evaluation_error"] = str(error)

                print(f"Evaluation failed: {error}")

        records.append(record)

    # Average judge scores across evaluated questions.
    summary = {
        metric: (
            round(
                totals[metric] / evaluated_count,
                4
            )
            if evaluated_count
            else None
        )
        for metric in METRIC_NAMES
    }

    summary.update({
        "question_count": len(dataset),

        "answerable_questions": answerable_count,

        "evaluated_questions": evaluated_count,

        "evaluation_errors": evaluation_errors,

        "unanswerable_questions": unanswerable_count,

        "abstention_accuracy": (
            round(
                correct_abstentions / unanswerable_count,
                4
            )
            if unanswerable_count
            else None
        ),

        "false_abstention_rate": (
            round(
                false_abstentions / answerable_count,
                4
            )
            if answerable_count
            else None
        ),

        "average_latency_seconds": round(
            total_latency / len(dataset),
            4
        )
    })

    output = {
        "summary": summary,
        "records": records
    }

    output_path = Path(
        "data/generation_evaluation_results.json"
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== GENERATION EVALUATION =====")

    print(json.dumps(summary, indent=4))

    print(f"\nResults saved to {output_path}")