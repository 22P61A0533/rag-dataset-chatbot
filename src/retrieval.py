
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import chromadb

from document_processor import load_documents


# Step 1: Load documents
documents = load_documents()

print("Total documents:", len(documents))


# Step 2: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Step 3: Connect to ChromaDB
client = chromadb.PersistentClient(path="vector_db/chroma_db")

collection = client.get_or_create_collection(
    name="college_faq",
    metadata={"hnsw:space": "cosine"}
)


# Step 4: Automatically populate the database if empty
if collection.count() == 0:

    print("Initializing FAQ vector database...")

    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    ids = [f"faq_{i}" for i in range(len(documents))]

    metadatas = [
        {
            "source": "college_faq.csv",
            "record_number": i
        }
        for i in range(len(documents))
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print("FAQ vector database initialized successfully!")


print("Total records in database:", collection.count())


# Step 5: Create the keyword search model
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

document_vectors = vectorizer.fit_transform(documents)


# Step 6: Create the hybrid retrieval function
def retrieve_documents(question, top_k=10):

    # A. Convert the question into an embedding
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # B. Search all documents using semantic search
    total_documents = collection.count()

    semantic_results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=total_documents,
        include=["documents", "metadatas", "distances"]
    )

    # C. Convert the question into a keyword vector
    question_vector = vectorizer.transform([question])

    candidates = []

    # D. Calculate scores for every retrieved document
    for i, distance in enumerate(semantic_results["distances"][0]):

        document = semantic_results["documents"][0][i]
        metadata = semantic_results["metadatas"][0][i]

        record_number = metadata["record_number"]

        # Semantic similarity
        semantic_score = 1 - distance

        # Keyword similarity
        keyword_score = cosine_similarity(
            question_vector,
            document_vectors[record_number]
        )[0][0]

        # Combine both scores
        hybrid_score = (
            0.5 * semantic_score +
            0.5 * keyword_score
        )

        candidates.append({
            "document": document,
            "metadata": metadata,
            "distance": distance,
            "semantic_score": semantic_score,
            "keyword_score": keyword_score,
            "hybrid_score": hybrid_score
        })

    # E. Sort documents by hybrid score
    candidates.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    # F. Display the top results
    print("\nTop Hybrid Search Results:\n")

    for i, candidate in enumerate(candidates[:top_k]):

        print(f"Result: {i + 1}")
        print("Hybrid Score:", round(candidate["hybrid_score"], 4))
        print("Semantic Score:", round(candidate["semantic_score"], 4))
        print("Keyword Score:", round(candidate["keyword_score"], 4))
        print("Distance:", round(candidate["distance"], 4))
        print("Document:", candidate["document"])
        print("Metadata:", candidate["metadata"])
        print("-" * 60)

    # G. Return the top-ranked documents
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


# Step 7: Test retrieval
if __name__ == "__main__":

    user_question = input("Ask your question: ")

    retrieve_documents(user_question, top_k=10)
