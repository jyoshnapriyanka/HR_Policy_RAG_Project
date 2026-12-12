import json
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "Data" / "chunk_data" / "hr_policy_chunks.json"

EMBEDDINGS_DIR = PROJECT_ROOT / "Data" / "embedded_data"

OUTPUT_FILE = EMBEDDINGS_DIR / "hr_policy_embeddings.json"


# Embedding configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32


# Generate embeddings for HR policy chunks
def embed_hr_policy_chunks():

    # Load chunk data
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks found!")
        return

    # Load embedding model
    print("Loading embedding model...")

    embedder = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "batch_size": BATCH_SIZE,
            "normalize_embeddings": True
        }
    )

    # Extract text from chunks
    texts = [chunk["page_content"] for chunk in chunks]

    # Generate embeddings
    print("Generating embeddings...")

    vectors = embedder.embed_documents(texts)

    # Combine text, metadata and embeddings
    embedded_chunks = []

    for chunk, vector in zip(chunks, vectors):

        embedded_chunks.append({
            "page_content": chunk["page_content"],
            "metadata": chunk["metadata"],
            "embedding": vector
        })

    # Create output folder
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    # Save embeddings into JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(embedded_chunks, file, ensure_ascii=False)

    print("Embedding generation completed!")
    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(vectors))
    print("Vector dimensions:", len(vectors[0]))
    print("Embedding model:", MODEL_NAME)
    print("Saved file:", OUTPUT_FILE)


# Execute function
if __name__ == "__main__":
    embed_hr_policy_chunks()