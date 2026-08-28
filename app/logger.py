# app/ingestion/loader.py

from pathlib import Path


def load_documents(directory: Path):
    documents = []

    for path in directory.glob("*.txt"):
        documents.append({
            "source": path.name,
            "text": path.read_text(encoding="utf-8")
        })

    return documents