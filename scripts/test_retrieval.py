import json

from app.config import PROCESSED_DIR

from app.models import Chunk

from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker


def load_chunks():
    path = PROCESSED_DIR / "chunks.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    return [
        Chunk(**item)
        for item in data
    ]


def main():
    chunks = load_chunks()

    print(f"Loaded {len(chunks)} chunks.")

    bm25 = BM25Retriever(chunks)

    vector = VectorRetriever(chunks)
    vector.build_index()

    hybrid = HybridRetriever(
        vector_retriever=vector,
        bm25_retriever=bm25
    )

    reranker = Reranker()

    while True:
        query = input("\nQuery: ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        if not query:
            continue

        # Stage 1: Hybrid candidate retrieval
        candidate_results = hybrid.search(
            query,
            top_k=10
        )

        # Stage 2: Cross-encoder reranking
        results = reranker.rerank(
            query=query,
            results=candidate_results,
            top_k=5
        )

        for i, result in enumerate(
            results,
            start=1
        ):
            print("\n" + "=" * 70)

            print(f"Result {i}")
            print(f"Source: {result.source}")
            print(f"Chunk: {result.chunk_id}")
            print(f"RRF: {result.fusion_score}")
            print(f"Vector: {result.vector_score}")
            print(f"BM25: {result.bm25_score}")
            print(f"Rerank: {result.rerank_score}")

            print()
            print(result.text[:500])


if __name__ == "__main__":
    main()