from app.models import Chunk, Document


def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int, int]]:

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            paragraph_break = text.rfind(
                "\n\n",
                start,
                end,
            )

            if paragraph_break > start + chunk_size // 2:
                end = paragraph_break

        chunk_text_value = text[start:end].strip()

        if chunk_text_value:
            chunks.append(
                (
                    chunk_text_value,
                    start,
                    end,
                )
            )

        if end >= text_length:
            break

        start = max(
            end - overlap,
            start + 1,
        )

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[Chunk]:

    all_chunks: list[Chunk] = []

    for document in documents:

        document_chunks = chunk_text(
            document.text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, (text, start, end) in enumerate(document_chunks):

            chunk = Chunk(
                id=f"{document.source}::chunk-{index}",
                source=document.source,
                text=text,
                start_char=start,
                end_char=end,
            )

            all_chunks.append(chunk)

    return all_chunks