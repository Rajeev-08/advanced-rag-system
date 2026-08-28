from typing import Optional

from pydantic import BaseModel, Field


class Document(BaseModel):
    source: str
    text: str


class Chunk(BaseModel):
    id: str
    source: str
    text: str

    start_char: Optional[int] = None
    end_char: Optional[int] = None


class RetrievalResult(BaseModel):
    chunk_id: str
    source: str
    text: str

    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    fusion_score: Optional[float] = None
    rerank_score: Optional[float] = None


class QueryTransformation(BaseModel):
    rewritten_query: str
    sub_queries: list[str] = Field(default_factory=list)


class ContextGrade(BaseModel):
    sufficient: bool
    reason: str
    suggested_query: Optional[str] = None


class AnswerResult(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    abstained: bool = False