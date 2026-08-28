from app.models import RetrievalResult


class HybridRetriever:
    def __init__(
        self,
        vector_retriever,
        bm25_retriever,
        rrf_k: int = 60
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 10
    ):
        vector_results = self.vector_retriever.search(
            query,
            top_k=top_k
        )

        bm25_results = self.bm25_retriever.search(
            query,
            top_k=top_k
        )

        combined = {}

        for rank, result in enumerate(
            vector_results,
            start=1
        ):
            if result.chunk_id not in combined:
                combined[result.chunk_id] = {
                    "result": result,
                    "score": 0.0
                }

            combined[result.chunk_id]["score"] += (
                1 / (self.rrf_k + rank)
            )

        for rank, result in enumerate(
            bm25_results,
            start=1
        ):
            if result.chunk_id not in combined:
                combined[result.chunk_id] = {
                    "result": result,
                    "score": 0.0
                }

            combined[result.chunk_id]["score"] += (
                1 / (self.rrf_k + rank)
            )

            existing = combined[result.chunk_id]["result"]

            if result.bm25_score is not None:
                existing.bm25_score = result.bm25_score

        ranked = sorted(
            combined.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        output = []

        for item in ranked[:top_k]:
            result = item["result"]
            result.fusion_score = item["score"]
            output.append(result)

        return output