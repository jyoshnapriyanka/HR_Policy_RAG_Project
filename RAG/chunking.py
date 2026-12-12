import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "Data" / "processed" / "hr_policy_documents.json"

CHUNK_DATA_DIR = PROJECT_ROOT / "Data" / "chunk_data"

OUTPUT_FILE = CHUNK_DATA_DIR / "hr_policy_chunks.json"


# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# Create chunks from HR policy documents
def chunk_hr_policy_documents():

    # Load extracted PDF data
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    documents = []

    # Convert JSON records into LangChain Documents
    for record in records:

        document = Document(
            page_content=record["page_content"],
            metadata=record["metadata"]
        )

        documents.append(document)

    # Initialize text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    # Split documents into chunks
    chunks = splitter.split_documents(documents)

    # Prepare output data
    chunk_data = []

    for index, chunk in enumerate(chunks):

        chunk_data.append({
            "page_content": chunk.page_content,
            "metadata": {
                **chunk.metadata,
                "chunk_index": index
            }
        })

    # Create output folder
    CHUNK_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save chunks into JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(chunk_data, file, indent=4, ensure_ascii=False)

    print("Chunking completed!")
    print("Total documents:", len(documents))
    print("Total chunks:", len(chunk_data))
    print("Saved file:", OUTPUT_FILE)


# Execute function
if __name__ == "__main__":
    chunk_hr_policy_documents()