from sentence_transformers import CrossEncoder

from app.models import RetrievalResult


class Reranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        print(f"Loading reranker: {model_name}")

        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 5
    ) -> list[RetrievalResult]:

        if not results:
            return []

        pairs = [
            [query, result.text]
            for result in results
        ]

        scores = self.model.predict(pairs)

        for result, score in zip(results, scores):
            result.rerank_score = float(score)

        ranked_results = sorted(
            results,
            key=lambda result: (
                result.rerank_score
                if result.rerank_score is not None
                else float("-inf")
            ),
            reverse=True
        )

        return ranked_results[:top_k]