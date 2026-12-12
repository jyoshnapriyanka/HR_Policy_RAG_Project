# HR Policy RAG Assistant

A local Streamlit app that answers questions about HR policy PDFs using semantic search and retrieved supporting passages. It uses sentence-transformers embeddings and a local Qdrant database; no API key is required.

## Requirements

- Python 3.10 or later
- A policy PDF that you are allowed to process

## Setup on Windows

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Put your PDF file(s) in `Data/raw_data/`, then build the local search index:

```powershell
python -m RAG.run_pipeline
```

The first run downloads the sentence-transformers model. Start the app with:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Privacy

Policy PDFs, extracted text, embeddings, and the Qdrant database are local working data and are excluded from Git. Do not commit confidential or personal information. Only add documents you have permission to use.

This is a demo assistant, not official HR or legal advice. Check the original policy before relying on an answer.
