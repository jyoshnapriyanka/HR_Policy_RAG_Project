
import json
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "Data" / "embedded_data" / "hr_policy_embeddings.json"

QDRANT_DIR = PROJECT_ROOT / "Data" / "qdrant_db"


# Qdrant configuration
COLLECTION_NAME = "hr_policy_collection"

BATCH_SIZE = 100


# Connect to Qdrant
def get_qdrant_client():

    client = QdrantClient(path=str(QDRANT_DIR))

    return client


# Store embeddings in Qdrant
def store_embeddings():

    # Load embedding data
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No embeddings found!")
        return

    # Get vector dimensions automatically
    vector_size = len(chunks[0]["embedding"])

    # Connect to Qdrant
    client = get_qdrant_client()

    # Recreate collection for a fresh ingestion
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )

    print("Qdrant collection created!")

    # Insert vectors in batches
    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        points = []

        for chunk in batch:

            point_id = str(uuid.uuid4())

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=chunk["embedding"],
                    payload={
                        "page_content": chunk["page_content"],
                        "metadata": chunk["metadata"]
                    }
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )

        print("Inserted:", min(start + BATCH_SIZE, len(chunks)))

    # Check database
    info = client.get_collection(COLLECTION_NAME)

    print("\nQdrant storage completed!")
    print("Collection:", COLLECTION_NAME)
    print("Vector dimensions:", vector_size)
    print("Total vectors:", info.points_count)
    print("Database location:", QDRANT_DIR)


# Execute function
if __name__ == "__main__":
    store_embeddings()
