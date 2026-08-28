from app.models import ContextGrade


class ContextGrader:
    def __init__(
        self,
        strong_score_threshold: float = 2.5,
        margin_threshold: float = 4.0,
    ):
        self.strong_score_threshold = strong_score_threshold
        self.margin_threshold = margin_threshold

    def grade(
        self,
        question: str,
        results,
        retrieval_query: str | None = None,
    ) -> ContextGrade:

        fallback_query = (
            retrieval_query
            if retrieval_query
            else question
        )

        if not results:
            return ContextGrade(
                sufficient=False,
                reason="No evidence was retrieved.",
                suggested_query=fallback_query,
            )

        top_score = results[0].rerank_score

        if top_score is None:
            return ContextGrade(
                sufficient=False,
                reason="No reranker score was available.",
                suggested_query=fallback_query,
            )

        second_score = None

        if len(results) > 1:
            second_score = results[1].rerank_score

        margin = None

        if (
            second_score is not None
            and top_score is not None
        ):
            margin = top_score - second_score

        # Case 1:
        # Clearly strong top result
        if top_score >= self.strong_score_threshold:
            return ContextGrade(
                sufficient=True,
                reason=(
                    f"Top retrieved evidence has a strong "
                    f"reranker score of {top_score:.2f}."
                ),
                suggested_query=None,
            )

        # Case 2:
        # Moderate top score but very large separation
        # from the next candidate
        if (
            margin is not None
            and top_score > 0
            and margin >= self.margin_threshold
        ):
            return ContextGrade(
                sufficient=True,
                reason=(
                    f"Top evidence has moderate relevance "
                    f"({top_score:.2f}) but is clearly separated "
                    f"from the next candidate by a margin of "
                    f"{margin:.2f}."
                ),
                suggested_query=None,
            )

        # Otherwise treat as insufficient
        reason = (
            f"Retrieved evidence is not confidently sufficient. "
            f"Top reranker score: {top_score:.2f}"
        )

        if margin is not None:
            reason += (
                f", margin over second result: "
                f"{margin:.2f}."
            )
        else:
            reason += "."

        return ContextGrade(
            sufficient=False,
            reason=reason,
            suggested_query=fallback_query,
        )