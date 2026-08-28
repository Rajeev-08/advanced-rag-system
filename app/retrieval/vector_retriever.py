import chromadb
from sentence_transformers import SentenceTransformer

from app.models import RetrievalResult


class VectorRetriever:
    def __init__(
        self,
        chunks,
        persist_directory="storage/chroma"
    ):
        self.chunks = chunks

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={
                "hnsw:space": "cosine"
            }
        )

    def build_index(self):
        if self.collection.count() > 0:
            print(
                f"Vector index already contains "
                f"{self.collection.count()} chunks."
            )
            return

        print("Building vector index...")

        texts = [
            chunk.text
            for chunk in self.chunks
        ]

        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        ).tolist()

        ids = [
            chunk.id
            for chunk in self.chunks
        ]

        metadatas = [
            {
                "source": chunk.source
            }
            for chunk in self.chunks
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"Added {len(ids)} chunks "
            "to the vector index."
        )

    def search(
        self,
        query: str,
        top_k: int = 10
    ):
        if not query.strip():
            return []

        collection_size = self.collection.count()

        if collection_size == 0:
            return []

        top_k = min(
            top_k,
            collection_size
        )

        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        response = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        results = []

        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        for (
            chunk_id,
            text,
            metadata,
            distance
        ) in zip(
            ids,
            documents,
            metadatas,
            distances
        ):
            # With cosine distance:
            # similarity = 1 - cosine_distance
            similarity = 1.0 - float(distance)

            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    source=metadata["source"],
                    text=text,
                    vector_score=similarity
                )
            )

        return results