import json
from pathlib import Path

from app.config import PROCESSED_DIR
from app.models import Chunk

from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker

from app.pipeline.rag_pipeline import RAGPipeline
from app.state import ConversationState


def load_chunks():
    path = PROCESSED_DIR / "chunks.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    return [
        Chunk(**item)
        for item in data
    ]


def load_gold_questions():
    gold_path = (
        Path(__file__).resolve().parent
        / "gold_questions.json"
    )

    return json.loads(
        gold_path.read_text(
            encoding="utf-8"
        )
    )


def build_pipeline():
    chunks = load_chunks()

    bm25 = BM25Retriever(chunks)

    vector = VectorRetriever(chunks)
    vector.build_index()

    hybrid = HybridRetriever(
        vector_retriever=vector,
        bm25_retriever=bm25,
    )

    reranker = Reranker()

    state = ConversationState(
        session_id="evaluation-session"
    )

    pipeline = RAGPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        state=state,
    )

    return pipeline


def main():
    questions = load_gold_questions()
    pipeline = build_pipeline()

    total = len(questions)

    retrieval_hits = 0
    answer_hits = 0
    abstention_hits = 0

    results_log = []

    for index, item in enumerate(
        questions,
        start=1,
    ):
        print("\n" + "=" * 70)
        print(
            f"[{index}/{total}] "
            f"{item['question']}"
        )
        print("=" * 70)

        # Clear conversation state so every
        # evaluation question is independent.
        pipeline.state.clear()

        result = pipeline.retrieve(
            item["question"]
        )

        answer_result = result["answer"]

        answer = answer_result.answer
        cited_sources = answer_result.sources
        abstained = answer_result.abstained

        # -------------------------------------------------
        # Retrieved evidence
        # -------------------------------------------------

        retrieved_sources = [
            evidence.source
            for evidence in result["results"]
        ]

        top_retrieved_sources = [
            evidence.source
            for evidence in result["results"][:3]
        ]

        top_rerank_scores = [
            (
                round(
                    evidence.rerank_score,
                    3,
                )
                if evidence.rerank_score
                is not None
                else None
            )
            for evidence
            in result["results"][:3]
        ]

        # -------------------------------------------------
        # 1. Retrieval source accuracy
        # -------------------------------------------------

        expected_source = item[
            "expected_source"
        ]

        if expected_source is None:
            # Unsupported question.
            # Retrieval isn't expected to find
            # one particular source.
            retrieval_correct = True
        else:
            retrieval_correct = (
                expected_source
                in retrieved_sources
            )

        if retrieval_correct:
            retrieval_hits += 1

        # -------------------------------------------------
        # 2. Answer keyword accuracy
        # -------------------------------------------------

        must_contain = item.get(
            "must_contain",
            [],
        )

        answer_lower = answer.lower()

        answer_correct = all(
            expected.lower()
            in answer_lower
            for expected
            in must_contain
        )

        if answer_correct:
            answer_hits += 1

        # -------------------------------------------------
        # 3. Abstention accuracy
        # -------------------------------------------------

        expected_abstention = item[
            "should_abstain"
        ]

        abstention_correct = (
            abstained
            == expected_abstention
        )

        if abstention_correct:
            abstention_hits += 1

        # -------------------------------------------------
        # Print result
        # -------------------------------------------------

        print(
            f"Retrieval: "
            f"{'PASS' if retrieval_correct else 'FAIL'}"
        )

        print(
            f"Answer: "
            f"{'PASS' if answer_correct else 'FAIL'}"
        )

        print(
            f"Abstention: "
            f"{'PASS' if abstention_correct else 'FAIL'}"
        )

        print(
            "\nTop retrieved sources:"
        )

        for source in top_retrieved_sources:
            print(
                f"- {source}"
            )

        print(
            "\nTop rerank scores:"
        )

        for score in top_rerank_scores:
            print(
                f"- {score}"
            )

        print(
            f"\nModel abstained: "
            f"{abstained}"
        )

        print(
            f"Expected abstention: "
            f"{expected_abstention}"
        )

        print(
            "\nCited sources:"
        )

        if cited_sources:
            for source in cited_sources:
                print(
                    f"- {source}"
                )
        else:
            print(
                "- None"
            )

        print(
            "\nGenerated answer:"
        )

        print(answer)

        # -------------------------------------------------
        # Store detailed log
        # -------------------------------------------------

        results_log.append(
            {
                "question":
                    item["question"],

                "expected_source":
                    expected_source,

                "retrieved_sources":
                    retrieved_sources,

                "top_retrieved_sources":
                    top_retrieved_sources,

                "top_rerank_scores":
                    top_rerank_scores,

                "cited_sources":
                    cited_sources,

                "expected_keywords":
                    must_contain,

                "answer":
                    answer,

                "abstained":
                    abstained,

                "expected_abstention":
                    expected_abstention,

                "retrieval_correct":
                    retrieval_correct,

                "answer_correct":
                    answer_correct,

                "abstention_correct":
                    abstention_correct,

                "rewritten_query":
                    result["rewritten_query"],

                "sub_queries":
                    result["sub_queries"],

                "corrective_attempts":
                    result[
                        "corrective_attempts"
                    ],

                "corrective_queries":
                    result[
                        "corrective_queries"
                    ],

                "context_grade": {
                    "sufficient":
                        result[
                            "grade"
                        ].sufficient,

                    "reason":
                        result[
                            "grade"
                        ].reason,
                },
            }
        )

    # -------------------------------------------------
    # Final metrics
    # -------------------------------------------------

    retrieval_accuracy = (
        retrieval_hits / total
        if total
        else 0
    )

    answer_accuracy = (
        answer_hits / total
        if total
        else 0
    )

    abstention_accuracy = (
        abstention_hits / total
        if total
        else 0
    )

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print(
        f"Retrieval source accuracy: "
        f"{retrieval_accuracy:.2%}"
    )

    print(
        f"Answer keyword accuracy: "
        f"{answer_accuracy:.2%}"
    )

    print(
        f"Abstention accuracy: "
        f"{abstention_accuracy:.2%}"
    )

    # -------------------------------------------------
    # Save results
    # -------------------------------------------------

    evaluation_dir = (
        Path(__file__).resolve().parent
    )

    output_path = (
        evaluation_dir
        / "evaluation_results.json"
    )

    summary = {
        "total_questions":
            total,

        "retrieval_source_accuracy":
            retrieval_accuracy,

        "answer_keyword_accuracy":
            answer_accuracy,

        "abstention_accuracy":
            abstention_accuracy,

        "results":
            results_log,
    }

    output_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        f"\nDetailed results saved to:"
    )

    print(
        output_path
    )


if __name__ == "__main__":
    main()