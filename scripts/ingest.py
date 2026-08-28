import json

from app.config import (
    DATA_DIR,
    PROCESSED_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from app.ingestion.loader import load_documents
from app.ingestion.chunker import chunk_documents


def main():

    print("Loading documents...")

    documents = load_documents(DATA_DIR)

    if not documents:
        print(
            f"No documents found in {DATA_DIR}. "
            "Add .txt or .md files first."
        )
        return

    print(f"Loaded {len(documents)} documents.")

    chunks = chunk_documents(
        documents,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )

    print(f"Generated {len(chunks)} chunks.")

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = PROCESSED_DIR / "chunks.json"

    data = [
        chunk.model_dump()
        for chunk in chunks
    ]

    output_path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Saved chunks to: {output_path}")


if __name__ == "__main__":
    main()