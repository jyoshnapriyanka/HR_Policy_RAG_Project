import json
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "Data" / "raw_data"
PROCESSED_DATA_DIR = PROJECT_ROOT / "Data" / "processed"

OUTPUT_FILE = PROCESSED_DATA_DIR / "hr_policy_documents.json"


# Load PDF documents
def load_hr_policy_documents():

    documents = []

    # Get all PDF files
    pdf_files = list(RAW_DATA_DIR.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found!")
        return
    
    # Read each PDF
    for pdf in pdf_files:

        loader = PyPDFLoader(str(pdf))

        pages = loader.load()

        for page in pages:

            documents.append({
                "page_content": page.page_content,
                "metadata": page.metadata
            })

    # Create processed folder
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save extracted data into JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(documents, file, indent=4, ensure_ascii=False)

    print("PDF extraction completed!")
    print("Total PDF files:", len(pdf_files))
    print("Total pages:", len(documents))
    print("Saved file:", OUTPUT_FILE)


# Execute function
if __name__ == "__main__":
    load_hr_policy_documents()