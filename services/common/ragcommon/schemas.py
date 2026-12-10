"""Request/response contracts between services.

Having the contracts in one module means a breaking change shows up as a failing import
or validation error in every affected service, not as a silent mismatch at runtime.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ABSTAIN_MESSAGE = (
    "I could not find enough information in the indexed policy documents to answer this question reliably."
)

# ---------------------------------------------------------------- embedding service
class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)
    kind: Literal["query", "passage"] = "passage"
    dense: bool = True
    sparse: bool = False


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class EmbedResponse(BaseModel):
    model: str
    dim: int
    dense: list[list[float]] | None = None
    sparse: list[SparseVector] | None = None
    took_ms: float


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(..., min_length=1, max_length=100)


class RerankResponse(BaseModel):
    model: str
    scores: list[float]
    took_ms: float


# ---------------------------------------------------------------- retrieval service
class RetrieveRequest(BaseModel):
    query: str = Field(..., description="Original query text (needed for hybrid search and reranking)")
    dense_vector: list[float] | None = None
    sparse_vector: SparseVector | None = None
    top_k: int = Field(5, ge=1, le=50)
    mode: Literal["dense", "hybrid"] = "dense"
    rerank: bool = False
    rerank_candidates: int = Field(20, ge=1, le=100)
    collection: str | None = None
    doc_types: list[str] | None = None


class RetrievedChunk(BaseModel):
    id: str
    score: float
    dense_score: float | None = None
    rerank_score: float | None = None
    doc_id: str
    source: str
    title: str | None = None
    doc_type: str | None = None
    page: int | None = None
    page_end: int | None = None
    section: str | None = None
    chunk_index: int | None = None
    text: str


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunk]
    mode: str
    reranked: bool
    took_ms: float
    qdrant_ms: float
    rerank_ms: float | None = None
    max_dense_score: float | None = Field(None, description="Best cosine similarity among candidates (abstention gate)")


# ---------------------------------------------------------------- generation service
class GenerateRequest(BaseModel):
    question: str
    contexts: list[RetrievedChunk]
    max_tokens: int = Field(512, ge=16, le=4096)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    model: str | None = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    cited: list[int] = Field(default_factory=list, description="1-based indexes of contexts cited by the answer")
    model: str
    provider: str
    usage: Usage
    llm_ms: float
    attempts: int


# ---------------------------------------------------------------- query api (public)
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    mode: Literal["dense", "hybrid"] | None = None
    rerank: bool | None = None
    use_cache: bool = True
    collection: str | None = Field(None, description="Override collection (used by experiments)")


class Citation(BaseModel):
    ref: int
    doc_id: str
    source: str
    title: str | None = None
    page: int | None = None
    page_end: int | None = None
    section: str | None = None
    score: float
    snippet: str


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[Citation]
    contexts: list[RetrievedChunk] = Field(default_factory=list)
    retrieval: dict
    usage: Usage
    timings_ms: dict[str, float]
    cache: str = "miss"
    config: dict
