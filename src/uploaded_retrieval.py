
import chromadb

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from uploaded_dataset_store import model, client


def retrieve_uploaded_documents(dataset_id, question, top_k=3):

    # Step 1: Connect to the uploaded dataset's collection
    collection_name = f"uploaded-{dataset_id}"

    collection = client.get_collection(name=collection_name)

    total_documents = collection.count()

    if total_documents == 0:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
            "hybrid_scores": [[]]
        }

    # Step 2: Get all documents and metadata
    stored_data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = stored_data["documents"]
    metadata_list = stored_data["metadatas"]

    # Step 3: Create a keyword search model for this dataset
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english"
    )

    document_vectors = vectorizer.fit_transform(documents)

    # Step 4: Convert the question into an embedding
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # Step 5: Search the uploaded collection semantically
    semantic_results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=total_documents,
        include=["documents", "metadatas", "distances"]
    )

    # Step 6: Convert the question into a keyword vector
    question_vector = vectorizer.transform([question])

    # Map each record number to its keyword vector
    record_vectors = {
        metadata["record_number"]: document_vectors[index]
        for index, metadata in enumerate(metadata_list)
    }

    candidates = []

    # Step 7: Calculate hybrid scores
    for i, distance in enumerate(semantic_results["distances"][0]):

        document = semantic_results["documents"][0][i]
        metadata = semantic_results["metadatas"][0][i]

        record_number = metadata["record_number"]

        semantic_score = 1 - distance

        keyword_score = cosine_similarity(
            question_vector,
            record_vectors[record_number]
        )[0][0]

        hybrid_score = (
            0.5 * semantic_score +
            0.5 * keyword_score
        )

        candidates.append({
            "document": document,
            "metadata": metadata,
            "distance": distance,
            "hybrid_score": hybrid_score
        })

    # Step 8: Sort by highest hybrid score
    candidates.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    # Step 9: Select top-k documents
    top_candidates = candidates[:top_k]

    return {
        "documents": [
            [item["document"] for item in top_candidates]
        ],
        "metadatas": [
            [item["metadata"] for item in top_candidates]
        ],
        "distances": [
            [item["distance"] for item in top_candidates]
        ],
        "hybrid_scores": [
            [item["hybrid_score"] for item in top_candidates]
        ]
    }
