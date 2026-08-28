import json

from app.config import PROCESSED_DIR
from app.models import Chunk

from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker

from app.pipeline.rag_pipeline import RAGPipeline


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

    bm25 = BM25Retriever(chunks)

    vector = VectorRetriever(chunks)
    vector.build_index()

    hybrid = HybridRetriever(
        vector_retriever=vector,
        bm25_retriever=bm25,
    )

    reranker = Reranker()

    pipeline = RAGPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
    )

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {
            "exit",
            "quit",
        }:
            break

        result = pipeline.retrieve(question)

        print("\nOriginal:")
        print(result["original_question"])

        print("\nRewritten:")
        print(result["rewritten_query"])

        print("\nSub-queries:")

        if result["sub_queries"]:
            for i, sub_query in enumerate(
                result["sub_queries"],
                start=1,
            ):
                print(f"{i}. {sub_query}")
        else:
            print("None")
        print("\nContext grade:")




        print(
            f"Sufficient: "
            f"{result['grade'].sufficient}"
        )

        print(
            f"Reason: "
            f"{result['grade'].reason}"
        )

        print(
            f"Corrective attempts: "
            f"{result['corrective_attempts']}"
        )

        if result["corrective_queries"]:
            print("\nCorrective queries:")

            for query in result[
                "corrective_queries"
            ]:
                print(f"- {query}")




        print("\nTop evidence:")

        for i, item in enumerate(
            result["results"],
            start=1,
        ):
            print("\n" + "=" * 70)
            print(f"Result {i}")
            print(f"Source: {item.source}")
            print(f"Chunk: {item.chunk_id}")
            print(f"Rerank: {item.rerank_score}")
            print()
            print(item.text[:500])
        print("\nFinal answer:")
        print(result["answer"].answer)

        print(
            f"\nAbstained: "
            f"{result['answer'].abstained}"
        )

        if result["answer"].sources:
            print("\nSources:")

            for source in result["answer"].sources:
                print(f"- {source}")
        print("\nConversation state:")
        print(result["state"])

if __name__ == "__main__":
    main()