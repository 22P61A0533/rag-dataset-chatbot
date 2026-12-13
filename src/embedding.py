
import numpy as np
import os

from sentence_transformers import SentenceTransformer
from document_processor import load_documents


# Step 1: Load prepared documents
documents = load_documents()

print("Total documents:", len(documents))


# Step 2: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Step 3: Generate embeddings
embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True
)


# Step 4: Create storage folder
os.makedirs("vector_db", exist_ok=True)


# Step 5: Save embeddings
np.save("vector_db/embeddings.npy", embeddings)


# Step 6: Display results
print("\nEmbedding generation completed!")
print("Embedding shape:", embeddings.shape)
print("First document embedding:")
print(embeddings[0])
