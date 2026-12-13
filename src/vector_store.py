
import chromadb
import numpy as np

from document_processor import load_documents


# Step 1: Load documents
documents = load_documents()


# Step 2: Load saved embeddings
embeddings = np.load("vector_db/embeddings.npy")


# Step 3: Create a persistent ChromaDB client
client = chromadb.PersistentClient(path="vector_db/chroma_db")


# Step 4: Create or access a collection
collection = client.get_or_create_collection(
    name="college_faq",
    metadata={"hnsw:space": "cosine"}
)


# Step 5: Generate unique IDs
ids = [f"faq_{i}" for i in range(len(documents))]


# Step 6: Create metadata
metadatas = [
    {
        "source": "college_faq.csv",
        "record_number": i
    }
    for i in range(len(documents))
]


# Step 7: Store documents and embeddings
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)


# Step 8: Display database information
print("Documents stored successfully!")

print("Total records in database:", collection.count())

print("\nSample stored document:")
print(collection.peek())
