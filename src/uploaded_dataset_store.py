
import chromadb

from sentence_transformers import SentenceTransformer


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Connect to the existing persistent ChromaDB database
client = chromadb.PersistentClient(
    path="vector_db/chroma_db"
)


def store_uploaded_dataset(dataset_id, documents):

    if not documents:
        raise ValueError("No documents available to store.")

    # Generate embeddings for uploaded documents
    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Create a separate collection for this uploaded dataset
    collection_name = f"uploaded-{dataset_id}"

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    # Create unique document IDs
    ids = [
        f"{dataset_id}_{i}"
        for i in range(len(documents))
    ]

    # Create document metadata
    metadatas = [
        {
            "dataset_id": dataset_id,
            "record_number": i + 1,
            "source": "uploaded_dataset"
        }
        for i in range(len(documents))
    ]

    # Store documents and embeddings
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return {
        "collection_name": collection_name,
        "total_records": collection.count()
    }
