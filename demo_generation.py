from src.core.config import config

from src.vectorstore import (
    QdrantStore,
    qdrant_session
)

from src.pipeline import RetrievalPipeline

from src.generation import (
    LLMClient,
    RAG_SYSTEM_PROMPT,
    build_context,
    build_prompt
)


with qdrant_session(
    mode=config.QDRANT_MODE
) as client:

    store = QdrantStore(
        client=client,
        mode=config.QDRANT_MODE
    )

    store.ensure_collections()

    retrieval_pipeline = RetrievalPipeline(store)

    llm = LLMClient()

    while True:

        query = input("\nEnter query (exit to quit): ")

        if query.strip().lower() == "exit":
            break

        if not query.strip():
            continue

        # Step 1: Retrieve relevant text chunks.
        retrieval_result = retrieval_pipeline.retrieve(
            query=query,
            text_top_k=5,
            image_top_k=0
        )

        # Step 2: Handle empty retrieval results.
        if not retrieval_result.text_results:

            print(
                "Insufficient information in the "
                "indexed documents."
            )

            continue

        # Step 3: Construct context.
        context, sources = build_context(
            retrieval_result.text_results
        )

        # Step 4: Construct the prompt.
        prompt = build_prompt(
            query=query,
            context=context
        )

        # Step 5: Generate a grounded answer.
        answer = llm.generate(
            prompt=prompt,
            system_instruction=RAG_SYSTEM_PROMPT
        )

        print("\n===== ANSWER =====\n")

        print(answer)

        print("\n===== RETRIEVED SOURCES =====")

        for source_id, result in sources.items():

            print(
                f"[{source_id}] "
                f"{result.source} | "
                f"Page: {result.page}"
            )