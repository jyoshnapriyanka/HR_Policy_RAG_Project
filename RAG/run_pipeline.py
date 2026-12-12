try:
    from .Data_loader import load_hr_policy_documents
    from .chunking import chunk_hr_policy_documents
    from .embedding import embed_hr_policy_chunks
    from .stored_vector_db import store_embeddings
except ImportError:
    from Data_loader import load_hr_policy_documents
    from chunking import chunk_hr_policy_documents
    from embedding import embed_hr_policy_chunks
    from stored_vector_db import store_embeddings


def run_pipeline() -> None:
    print("Step 1/4: Loading PDF documents")
    load_hr_policy_documents()
    print("Step 2/4: Chunking documents")
    chunk_hr_policy_documents()
    print("Step 3/4: Generating embeddings")
    embed_hr_policy_chunks()
    print("Step 4/4: Storing vectors in Qdrant")
    store_embeddings()
    print("Ingestion pipeline completed.")


if __name__ == "__main__":
    run_pipeline()
