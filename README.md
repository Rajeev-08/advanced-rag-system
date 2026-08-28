# Advanced RAG System

An advanced Retrieval-Augmented Generation (RAG) system for grounded question answering over a small document collection.

The system goes beyond naive vector `top-k` retrieval by combining:

- Query rewriting and decomposition
- Dense vector retrieval
- BM25 sparse retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Context confidence grading
- Corrective retrieval
- Grounded answer generation with citations
- Abstention when evidence is insufficient
- Multi-turn conversational state
- Inspectable retrieval traces
- Lightweight Streamlit UI
- Automated evaluation harness

---

## Overview

The application answers questions over a collection of internal-style policy and engineering documents.

Instead of sending the user question directly to a vector database and passing the first few chunks to an LLM, the system uses a multi-stage retrieval pipeline designed to improve relevance and reduce hallucinations.

A typical request follows this flow:

```text
User Question
      |
      v
Conversation-Aware Query Transformation
      |
      v
Rewritten Query + Optional Sub-Queries
      |
      +--------------------+
      |                    |
      v                    v
Dense Retrieval         BM25 Retrieval
      |                    |
      +---------+----------+
                |
                v
       Reciprocal Rank Fusion
                |
                v
        Cross-Encoder Reranking
                |
                v
        Context Confidence Grade
                |
        +-------+-------+
        |               |
   Sufficient        Insufficient
        |               |
        |          Corrective Retrieval
        |               |
        +-------+-------+
                |
                v
       Grounded Answer Generation
                |
                v
       Citations / Abstention
```

---

## Features

### 1. Query Transformation

Before retrieval, the user query is rewritten into a clearer standalone retrieval query.

For example:

```text
User:
What happens if those limits are exceeded?

Previous turn:
What are the rate limits for the Starter and Professional tiers?

Rewritten:
What happens if the API rate limits for the Starter and Professional tiers are exceeded?
```

This allows follow-up questions containing references such as:

- "those limits"
- "that policy"
- "it"
- "they"

to be resolved using conversation history.

The transformer can also decompose a question containing multiple information needs into independent sub-queries.

Example:

```text
Question:
What are the rate limits for the Starter and Professional tiers?

Sub-queries:
1. What are the API rate limits for the Starter tier?
2. What are the API rate limits for the Professional tier?
```

---

### 2. Hybrid Retrieval

The system combines two complementary retrieval techniques.

#### Dense Retrieval

Semantic retrieval uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Embeddings are stored in a persistent Chroma vector database using cosine distance.

Dense retrieval is useful when the wording of the query differs from the wording in the document.

#### BM25 Retrieval

BM25 provides lexical retrieval based on exact terms and token frequency.

It is particularly useful for:

- policy names
- technical terminology
- numbers
- abbreviations
- exact keywords

Using dense and sparse retrieval together improves robustness compared with either approach alone.

---

### 3. Reciprocal Rank Fusion

Results from vector search and BM25 are combined using Reciprocal Rank Fusion.

The fusion score is calculated using:

```text
RRF(d) = Σ 1 / (k + rank(d))
```

where the implementation uses:

```text
k = 60
```

This avoids requiring vector similarity scores and BM25 scores to be directly comparable.

---

### 4. Cross-Encoder Reranking

The fused candidate set is reranked using:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Unlike embedding similarity, the cross-encoder evaluates the query and candidate text together.

This provides a stronger relevance signal before evidence is sent to the answer generator.

The reranker score is treated as a ranking signal rather than a calibrated probability.

---

### 5. Context Confidence Grading

The system evaluates whether the retrieved evidence is sufficiently trustworthy before generating an answer.

The current prototype uses two signals:

- Top cross-encoder reranker score
- Score margin between the top result and the second result

For example:

```text
Relevant API question

Top score:     1.417
Second score: -10.007
Margin:       11.424
```

Although the absolute top score is moderate, the very large margin indicates that one document is substantially more relevant than the alternatives.

By comparison, an unsupported question may produce:

```text
Top score:     1.810
Second score:  1.086
Margin:        0.724
```

The small separation indicates ambiguity, so the system abstains rather than answering from weak evidence.

The thresholds used in this prototype are empirically selected for the small evaluation dataset and are not assumed to be universally calibrated.

---

### 6. Corrective Retrieval

When the evidence is graded as insufficient, the pipeline can perform another retrieval attempt using a corrective query.

The corrective query is based on the standalone rewritten retrieval query rather than the potentially ambiguous original user wording.

The pipeline currently limits corrective retrieval to:

```text
1 attempt
```

to prevent uncontrolled retrieval loops.

---

### 7. Grounded Answer Generation

The LLM is instructed to answer only from retrieved evidence.

The answer-generation prompt enforces the following behavior:

- Use only supplied context
- Do not rely on outside knowledge
- Preserve important numbers, dates, names, and limits
- Cite factual claims
- Do not invent sources
- Explicitly state when information is unsupported

Evidence is formatted using numbered references:

```text
[1]
Source: doc_05_api_rate_limiting_standards.txt
Chunk: doc_05_api_rate_limiting_standards.txt::chunk-0

...
```

The generated answer then references evidence using:

```text
[1]
[2]
```

Citation numbers are mapped back to source filenames programmatically.

Unicode citation brackets such as:

```text
【1】
```

are normalized to:

```text
[1]
```

before source extraction.

---

### 8. Abstention

If retrieval confidence is insufficient, the system does not ask the model to guess.

Instead, it returns:

```text
I don't have enough evidence in the provided documents to answer that reliably.
```

Example:

```text
Question:
What is DotKonnekt's employee stock option policy?

Result:
I don't have enough evidence in the provided documents to answer that reliably.
```

This behavior is intentionally conservative and is designed to reduce hallucinations.

---

### 9. Multi-Turn Conversation State

Conversation state is stored in memory for the current session.

Each turn records:

```text
timestamp
question
answer
rewritten_query
sub_queries
corrective_attempts
abstained
sources
```

Previous turns are provided to the query transformer so follow-up questions can be converted into standalone retrieval queries.

The complete state can also be inspected through the Streamlit interface.

---

## Project Structure

```text
advanced-rag-system/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── prompts.py
│   ├── state.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── chunker.py
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── query_transformer.py
│   │   ├── vector_retriever.py
│   │   ├── bm25_retriever.py
│   │   ├── hybrid_retriever.py
│   │   ├── reranker.py
│   │   └── context_grader.py
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── answer_generator.py
│   │   └── citation_builder.py
│   │
│   └── pipeline/
│       ├── __init__.py
│       └── rag_pipeline.py
│
├── data/
│   ├── raw/
│   └── processed/
│       └── chunks.json
│
├── storage/
│   └── chroma/
│
├── scripts/
│   ├── __init__.py
│   ├── ingest.py
│   ├── test_pipeline.py
│   ├── test_retrieval.py
│   └── test_query_transformer.py
│
├── evaluation/
│   ├── gold_questions.json
│   ├── evaluate.py
│   └── evaluation_results.json
│
├── transcripts/
│   └── sample_run.txt
│
├── ui/
│   └── streamlit_app.py
│
├── .streamlit/
│   └── config.toml
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Knowledge Base

The demonstration knowledge base contains 12 internal-style documents covering topics such as:

- Remote work
- Paid time off
- Production incident management
- API rate limiting
- Data retention
- Hardware policies
- AWS cost management
- Expense reimbursement
- LLM governance
- Professional learning stipend

Documents are loaded from:

```text
data/raw/
```

During ingestion they are split into overlapping chunks.

Current configuration:

```text
Chunk size:    700 characters
Chunk overlap: 100 characters
```

The current 12-document dataset produces 15 chunks.

---

## Models

### Embedding Model

```text
sentence-transformers/all-MiniLM-L6-v2
```

Reasons for choosing it:

- Runs locally
- No embedding API cost
- Small model size
- Fast enough for a local demonstration
- Strong baseline for semantic search

---

### Reranker

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Reasons:

- Runs locally
- Designed for query-document relevance ranking
- Stronger relevance estimation than embedding similarity alone
- Suitable for reranking a small candidate set

---

### Language Model

The query transformation and grounded answer generation stages use Groq through the official Python client.

The exact model is configured through:

```text
GROQ_MODEL
```

in the environment rather than being hard-coded.

This makes the system easier to run with any compatible Groq-hosted model available to the user's account.

The LLM is used only where generative reasoning is useful:

- Query transformation
- Query decomposition
- Grounded answer generation

Embedding, BM25 retrieval, fusion, reranking, context confidence grading, citation extraction, and conversation-state handling are implemented locally.

---

## Prompt Design

Prompting is intentionally separated by responsibility.

### Query Transformation Prompt

The query transformer is instructed to:

- Rewrite queries into standalone retrieval questions
- Resolve references using recent conversation history
- Preserve exact entity names and constraints
- Decompose multi-part questions when useful
- Never answer the question itself
- Return structured JSON

Expected output format:

```json
{
  "rewritten_query": "string",
  "sub_queries": []
}
```

Structured JSON reduces parsing ambiguity and keeps retrieval behavior deterministic.

---

### Grounded Answer Prompt

The answer-generation prompt explicitly tells the model:

```text
Use ONLY the supplied evidence.
Do not use outside knowledge.
Every factual claim must be supported by evidence.
Use ASCII citations such as [1].
Do not invent policies, numbers, dates, names, or sources.
```

This separates retrieval confidence from generation.

If the context grader determines evidence is insufficient, the generator is not called and the system abstains deterministically.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Rajeev-08/advanced-rag-system.git
cd advanced-rag-system
```

---

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Configure environment variables

Create:

```text
.env
```

Example:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_available_groq_model
```

Do not commit `.env` to source control.

A safe template is provided as:

```text
.env.example
```

---

## Ingest Documents

Place text or Markdown documents in:

```text
data/raw/
```

Then run:

```bash
python -m scripts.ingest
```

This:

1. Loads the source documents
2. Chunks them
3. Writes processed chunks
4. Builds or prepares the persistent vector index

---

## Run Terminal Demo

```bash
python -m scripts.test_pipeline
```

Example:

```text
Question:
What are the rate limits for the Starter and Professional tiers?

Answer:
Starter Tier: 100 RPM, burst up to 150 RPM.
Professional Tier: 500 RPM, burst up to 750 RPM. [1]
```

Follow-up:

```text
Question:
What happens if those limits are exceeded?

Rewritten:
What happens if the API rate limits for the Starter and Professional tiers are exceeded?

Answer:
The API responds with HTTP 429 Too Many Requests and provides
rate-limit and Retry-After headers. [1]
```

---

## Run Streamlit UI

Start the application from the project root:

```bash
python -m streamlit run ui/streamlit_app.py
```

The UI provides:

- Chat-based interaction
- Multi-turn context
- Grounded answers
- Sources
- Retrieval trace
- Rewritten queries
- Sub-queries
- Context-grading result
- Corrective-retrieval attempts
- Retrieved chunks
- Reranker scores
- Conversation-state dump
- Conversation reset

---

## Evaluation

A small deterministic evaluation harness is included.

Run:

```bash
python -m evaluation.evaluate
```

The evaluation measures:

### Retrieval Source Accuracy

Checks whether the expected source appears in the final reranked retrieval results.

### Answer Keyword Accuracy

Checks whether required factual values are present in the generated answer.

### Abstention Accuracy

Checks whether the system correctly answers supported questions and abstains on unsupported questions.

---

## Current Evaluation Results

On the included six-question evaluation set:

```text
Retrieval source accuracy: 100.00%
Answer keyword accuracy:   100.00%
Abstention accuracy:       100.00%
```

The test set includes:

- Direct factual retrieval
- API behavior
- Employee policy retrieval
- Data-retention retrieval
- Unsupported-policy abstention

Detailed results are stored in:

```text
evaluation/evaluation_results.json
```

These results demonstrate behavior on the included small evaluation dataset and should not be interpreted as general benchmark performance.

---

## Example Failure Handling

An intentionally unsupported question is included in the evaluation:

```text
What is DotKonnekt's employee stock option policy?
```

The top retrieval scores are relatively close:

```text
1.810
1.086
-3.548
```

No document contains sufficient evidence about the requested policy.

The system therefore returns:

```text
I don't have enough evidence in the provided documents to answer that reliably.
```

rather than generating an unsupported policy.

This is an important design goal of the system.

---

## Sample Transcript

A complete multi-turn example is available at:

```text
transcripts/sample_run.txt
```

The transcript demonstrates:

1. Direct question answering
2. Query decomposition
3. Citation generation
4. Conversation-aware follow-up rewriting
5. Grounded follow-up answering
6. Missing-evidence detection
7. Abstention

---

## Design Decisions

### Why not naive vector top-k?

Naive vector retrieval has several weaknesses:

- Lexically important terms can be missed
- Similarity scores are not necessarily relevance scores
- Multi-part questions may retrieve incomplete evidence
- Follow-up questions may be ambiguous
- Irrelevant top-k chunks may still be passed to the LLM
- The generator may confidently answer from weak context

This project adds explicit stages to address those problems.

---

### Why RRF?

Vector and BM25 scores use different numerical scales.

Directly averaging them would require normalization assumptions.

RRF instead uses rank position, making fusion simple and robust.

---

### Why a cross-encoder?

Dense retrieval is optimized for quickly finding candidate passages.

A cross-encoder is slower but evaluates query-document relevance jointly.

The system therefore uses dense/BM25 retrieval for candidate generation and the cross-encoder only on a small set of candidates.

---

### Why confidence grading before generation?

Retrieving something does not necessarily mean useful evidence was found.

A separate confidence stage enables the system to distinguish:

```text
retrieved documents
```

from:

```text
sufficient evidence
```

This makes explicit abstention and corrective retrieval possible.

---

## Limitations

### Small Dataset

The current demonstration uses only 12 source documents and 15 chunks.

Performance on a large knowledge base would require more careful indexing, retrieval tuning, and evaluation.

### Character-Based Chunking

The current chunker uses overlapping character windows with paragraph-aware boundaries.

A production system could use:

- token-aware chunking
- semantic chunking
- document-structure-aware splitting

### Confidence Thresholds

The context grader uses empirically chosen reranker-score and margin thresholds.

Cross-encoder scores are not calibrated probabilities.

A production system could use:

- calibrated confidence models
- learned relevance classifiers
- LLM-based evidence grading
- larger validation datasets

### Evaluation Dataset Size

The included evaluation contains six questions.

The reported 100% scores therefore demonstrate correctness on the included test set only and are not a claim of general RAG accuracy.

A stronger benchmark would include:

- paraphrases
- adversarial queries
- multi-hop questions
- conflicting documents
- partially answerable questions
- temporal questions
- citation precision
- retrieval Recall@K / MRR / nDCG

### In-Memory Conversation State

Conversation state persists only for the running application session.

It is not backed by an external database.

### Corrective Retrieval

The current pipeline performs at most one corrective retrieval attempt.

More sophisticated systems could use iterative or agentic retrieval with explicit termination criteria.

### Chroma Index Synchronization

The persistent vector index is reused between runs.

If the document collection changes, the index should be explicitly rebuilt or versioned to guarantee synchronization with the processed chunks.

### Hosted LLM Dependency

Query transformation and answer generation require access to the configured Groq model.

The retrieval and reranking stack itself runs locally.

---

## Potential Improvements

Future work could include:

- Larger evaluation suite
- Retrieval metrics such as Recall@K, MRR and nDCG
- Semantic chunking
- Metadata filtering
- Document-level reranking
- Query expansion
- Multi-hop retrieval
- Learned context-confidence model
- Persistent conversation storage
- Structured tracing
- Latency measurement
- Token and API-cost tracking
- Docker packaging
- Automated tests
- CI pipeline
- Configurable retrieval parameters through the UI

---

## Reproducibility

The system avoids hard-coding model-generated answers.

Every response is produced dynamically from:

```text
question
+
conversation state
+
retrieved document evidence
```

Retrieval traces, reranker scores, rewritten queries, citations, and state can all be inspected to understand how an answer was produced.

---

## Summary

This project demonstrates an advanced RAG pipeline that moves beyond a simple vector-search-plus-prompt architecture.

The implementation includes:

```text
Query transformation
        ↓
Dense + BM25 retrieval
        ↓
Reciprocal Rank Fusion
        ↓
Cross-encoder reranking
        ↓
Confidence grading
        ↓
Corrective retrieval
        ↓
Grounded generation
        ↓
Citations / abstention
```

The system is designed around a core principle:

> Retrieve evidence first, evaluate its quality, and only answer when the available evidence is strong enough.
