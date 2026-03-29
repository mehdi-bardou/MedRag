from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import uuid


# ── Ingestion ──────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    status: str
    document_id: str
    chunks_created: int
    filename: str
    message: str


# ── Chat / RAG ─────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str                          # "user" | "assistant"
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    query: str
    conversation_history: list[ChatMessage] = []
    top_k: int = 5
    use_reranking: bool = True


class SourceDocument(BaseModel):
    content: str
    metadata: dict
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    rewritten_query: str
    retrieval_scores: dict[str, float]   # precision@k, recall@k etc.
    latency_ms: float
    run_id: Optional[str] = None         # LangSmith trace ID


# ── Eval ───────────────────────────────────────────────────────────────────────

class EvalSample(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    ground_truth: str
    contexts: list[str] = []
    answer: str = ""


class EvalRunRequest(BaseModel):
    dataset_name: str = "medrag_golden_fr"
    sample_size: int = 20


class EvalMetrics(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    answer_correctness: float


class EvalRunResponse(BaseModel):
    run_id: str
    metrics: EvalMetrics
    sample_count: int
    duration_seconds: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Collections ────────────────────────────────────────────────────────────────

class CollectionInfo(BaseModel):
    name: str
    vectors_count: int
    status: str
