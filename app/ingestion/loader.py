from pathlib import Path

from app.models import Document


SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_documents(directory: Path) -> list[Document]:
    documents: list[Document] = []

    if not directory.exists():
        raise FileNotFoundError(
            f"Document directory does not exist: {directory}"
        )

    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        text = path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).strip()

        if not text:
            continue

        documents.append(
            Document(
                source=path.name,
                text=text,
            )
        )

    return documents