import json
import streamlit as st

from app.config import PROCESSED_DIR
from app.models import Chunk
from app.state import ConversationState

from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.vector_retriever import VectorRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker

from app.pipeline.rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="Advanced RAG System",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource
def load_pipeline():
    path = PROCESSED_DIR / "chunks.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    chunks = [
        Chunk(**item)
        for item in data
    ]

    bm25 = BM25Retriever(chunks)

    vector = VectorRetriever(chunks)
    vector.build_index()

    hybrid = HybridRetriever(
        vector_retriever=vector,
        bm25_retriever=bm25,
    )

    reranker = Reranker()

    state = ConversationState(
        session_id="streamlit-session"
    )

    pipeline = RAGPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        state=state,
    )

    return pipeline


pipeline = load_pipeline()


if "messages" not in st.session_state:
    st.session_state.messages = []


st.title("Advanced RAG System")

st.caption(
    "Hybrid Retrieval · Query Transformation · "
    "Reranking · Corrective Retrieval · Grounded Answers"
)


with st.sidebar:
    st.header("System")

    st.write(
        "This application answers questions only "
        "from the indexed document collection."
    )

    if st.button("Clear conversation"):
        pipeline.state.clear()
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("Session")

    st.code(
        pipeline.state.session_id
    )


for message in st.session_state.messages:
    with st.chat_message(
        message["role"]
    ):
        st.markdown(
            message["content"]
        )


question = st.chat_input(
    "Ask a question about the documents..."
)


if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner(
            "Retrieving and reasoning..."
        ):
            result = pipeline.retrieve(
                question
            )

        answer = result["answer"].answer

        st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        if result["answer"].abstained:
            st.warning(
                "The system abstained because "
                "the retrieved evidence was insufficient."
            )

        with st.expander(
            "Retrieval trace",
            expanded=False,
        ):
            st.markdown(
                "### Query transformation"
            )

            st.write(
                "**Original query:**"
            )

            st.code(
                result[
                    "original_question"
                ]
            )

            st.write(
                "**Rewritten query:**"
            )

            st.code(
                result[
                    "rewritten_query"
                ]
            )

            st.write(
                "**Sub-queries:**"
            )

            if result["sub_queries"]:
                for i, sub_query in enumerate(
                    result["sub_queries"],
                    start=1,
                ):
                    st.write(
                        f"{i}. {sub_query}"
                    )
            else:
                st.write("None")

            st.divider()

            st.markdown(
                "### Context grading"
            )

            st.write(
                f"**Sufficient:** "
                f"{result['grade'].sufficient}"
            )

            st.write(
                f"**Reason:** "
                f"{result['grade'].reason}"
            )

            st.write(
                f"**Corrective attempts:** "
                f"{result['corrective_attempts']}"
            )

            if result[
                "corrective_queries"
            ]:
                st.write(
                    "**Corrective queries:**"
                )

                for query in result[
                    "corrective_queries"
                ]:
                    st.write(
                        f"- {query}"
                    )

        with st.expander(
            "Retrieved evidence",
            expanded=False,
        ):
            for i, item in enumerate(
                result["results"],
                start=1,
            ):
                st.markdown(
                    f"### Evidence {i}"
                )

                st.write(
                    f"**Source:** "
                    f"`{item.source}`"
                )

                st.write(
                    f"**Chunk:** "
                    f"`{item.chunk_id}`"
                )

                st.write(
                    f"**Reranker score:** "
                    f"{item.rerank_score:.3f}"
                    if item.rerank_score
                    is not None
                    else
                    "**Reranker score:** N/A"
                )

                if (
                    item.vector_score
                    is not None
                ):
                    st.write(
                        f"**Vector score:** "
                        f"{item.vector_score:.3f}"
                    )

                if (
                    item.bm25_score
                    is not None
                ):
                    st.write(
                        f"**BM25 score:** "
                        f"{item.bm25_score:.3f}"
                    )

                if (
                    item.fusion_score
                    is not None
                ):
                    st.write(
                        f"**RRF score:** "
                        f"{item.fusion_score:.5f}"
                    )

                st.text(
                    item.text
                )

                st.divider()

        with st.expander(
            "Sources",
            expanded=False,
        ):
            if result[
                "answer"
            ].sources:
                for source in result[
                    "answer"
                ].sources:
                    st.write(
                        f"- `{source}`"
                    )
            else:
                st.write(
                    "No cited sources."
                )

        with st.expander(
            "Conversation state",
            expanded=False,
        ):
            st.json(
                result["state"]
            )