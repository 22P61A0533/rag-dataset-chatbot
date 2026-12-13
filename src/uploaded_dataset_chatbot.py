
from chatbot import (
    validate_context,
    generate_answer,
    FALLBACK,
    MODEL_NAME
)

from uploaded_retrieval import retrieve_uploaded_documents


def ask_uploaded_chatbot_with_sources(
    question,
    dataset_id,
    model_name=MODEL_NAME
):

    # Step 1: Retrieve documents from the uploaded dataset
    results = retrieve_uploaded_documents(
        dataset_id,
        question,
        top_k=3
    )

    documents = results["documents"][0]
    metadata_list = results["metadatas"][0]
    scores = results["hybrid_scores"][0]

    if not documents:
        return {
            "answer": FALLBACK,
            "sources": []
        }

    # Step 2: Prepare context
    context = "\n\n".join(documents)

    # Step 3: Prepare source information
    sources = []

    for document, metadata, score in zip(
        documents,
        metadata_list,
        scores
    ):
        sources.append({
            "document": document,
            "record_number": metadata["record_number"],
            "score": score
        })

    # Step 4: Validate context using selected model
    is_answerable = validate_context(
        question,
        context,
        model_name
    )

    if not is_answerable:
        return {
            "answer": FALLBACK,
            "sources": sources
        }

    # Step 5: Generate answer using selected model
    answer = generate_answer(
        question,
        context,
        model_name
    )

    return {
        "answer": answer,
        "sources": sources
    }
