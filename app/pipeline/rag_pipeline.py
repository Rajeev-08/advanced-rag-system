from app.retrieval.query_transformer import QueryTransformer
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.context_grader import ContextGrader
from app.generation.answer_generator import AnswerGenerator
from app.state import ConversationState

class RAGPipeline:
    def __init__(
        self,
        hybrid_retriever,
        reranker,
        max_corrective_attempts: int = 1,
        state: ConversationState | None = None,
    ):
        self.query_transformer = QueryTransformer()
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.context_grader = ContextGrader()
        self.answer_generator = AnswerGenerator()

        self.max_corrective_attempts = max_corrective_attempts

        self.state = state or ConversationState(
            session_id="default-session"
        )
    def _retrieve_queries(
        self,
        queries: list[str],
        rerank_query: str,
    ):
        all_candidates = {}

        for query in queries:
            results = self.hybrid_retriever.search(
                query,
                top_k=10,
            )

            for result in results:
                if result.chunk_id not in all_candidates:
                    all_candidates[result.chunk_id] = result

        candidates = list(
            all_candidates.values()
        )

        if not candidates:
            return []

        return self.reranker.rerank(
            query=rerank_query,
            results=candidates,
            top_k=5,
        )

    def retrieve(
        self,
        question: str,
        conversation_history: list | None = None,
    ):
        # -------------------------------------------------
        # 1. Query transformation
        # -------------------------------------------------
        transformation = self.query_transformer.transform(
            question,
            conversation_history=self.state.get_history(),
        )

        queries = [
            transformation.rewritten_query
        ]

        if transformation.sub_queries:
            queries.extend(
                transformation.sub_queries
            )

        # -------------------------------------------------
        # 2. Hybrid retrieval + reranking
        # -------------------------------------------------
        results = self._retrieve_queries(
        queries=queries,
        rerank_query=transformation.rewritten_query,
    )

        # -------------------------------------------------
        # 3. Context grading
        # -------------------------------------------------
        grade = self.context_grader.grade(
            question=question,
            results=results,
            retrieval_query=transformation.rewritten_query,
        )
        corrective_attempts = 0
        corrective_queries = []

        # -------------------------------------------------
        # 4. Corrective retrieval loop
        # -------------------------------------------------
        while (
            not grade.sufficient
            and corrective_attempts
            < self.max_corrective_attempts
        ):
            if not grade.suggested_query:
                break

            corrective_query = (
                grade.suggested_query
            )

            corrective_queries.append(
                corrective_query
            )

            corrective_results = self._retrieve_queries(
                queries=[corrective_query],
                rerank_query=corrective_query,
            )

            merged = {}

            for result in (
                results
                + corrective_results
            ):
                merged[
                    result.chunk_id
                ] = result

            merged_results = list(
                merged.values()
            )

            if merged_results:
                results = self.reranker.rerank(
                    query=corrective_query,
                    results=merged_results,
                    top_k=5,
                )

            grade = self.context_grader.grade(
                question=question,
                results=results,
                retrieval_query=corrective_query,
            )

            corrective_attempts += 1

        # -------------------------------------------------
        # 5. Grounded answer generation
        # -------------------------------------------------
        answer_result = (
            self.answer_generator.generate(
                question=question,
                results=results,
                context_grade=grade,
            )
        )
        self.state.add_turn(
            question=question,
            answer=answer_result.answer,
            metadata={
                "rewritten_query":
                    transformation.rewritten_query,
                "sub_queries":
                    transformation.sub_queries,
                "corrective_attempts":
                    corrective_attempts,
                "abstained":
                    answer_result.abstained,
                "sources":
                    answer_result.sources,
            },
        )

        # -------------------------------------------------
        # 6. Return pipeline trace
        # -------------------------------------------------
        return {
            "original_question":
                question,

            "rewritten_query":
                transformation.rewritten_query,

            "sub_queries":
                transformation.sub_queries,

            "results":
                results,

            "grade":
                grade,

            "corrective_attempts":
                corrective_attempts,

            "corrective_queries":
                corrective_queries,

            "answer":
                answer_result,

            "state": self.state.dump(),
        }