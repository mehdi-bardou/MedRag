import logging
import tempfile
import os
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query
from fastapi.responses import JSONResponse

from app.models.schemas import (
    IngestResponse,
    ChatRequest,
    ChatResponse,
    SourceDocument,
    EvalRunRequest,
    EvalRunResponse,
    CollectionInfo,
)
from app.services.ingestion import IngestionService
from app.services.vector_store import VectorStoreService
from app.services.rag_agent import RAGAgent
from app.eval.eval_service import EvalService

logger = logging.getLogger(__name__)

router = APIRouter()

# ── Dependency injection ───────────────────────────────────────────────────────

_vector_store: VectorStoreService | None = None
_rag_agent: RAGAgent | None = None
_eval_service: EvalService | None = None


def get_vector_store() -> VectorStoreService:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreService()
        _vector_store.ensure_collection()
    return _vector_store


def get_rag_agent(vs: VectorStoreService = Depends(get_vector_store)) -> RAGAgent:
    global _rag_agent
    if _rag_agent is None:
        _rag_agent = RAGAgent(vector_store=vs)
    return _rag_agent


def get_eval_service(
    vs: VectorStoreService = Depends(get_vector_store),
    agent: RAGAgent = Depends(get_rag_agent),
) -> EvalService:
    global _eval_service
    if _eval_service is None:
        _eval_service = EvalService(vector_store=vs, rag_agent=agent)
    return _eval_service


# ── Health ─────────────────────────────────────────────────────────────────────

@router.get("/health", tags=["system"])
async def health():
    return {"status": "ok", "service": "MedRAG-FR"}


@router.get("/collection", response_model=CollectionInfo, tags=["system"])
async def collection_info(vs: VectorStoreService = Depends(get_vector_store)):
    try:
        info = vs.get_collection_info()
        return CollectionInfo(**info)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Ingestion ──────────────────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
async def ingest_document(
    file: UploadFile = File(...),
    strategy: str = Query("semantic", enum=["semantic", "recursive"]),
    vs: VectorStoreService = Depends(get_vector_store),
):
    """Upload a PDF or DOCX medical document and ingest it into the vector store."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in (".pdf", ".docx", ".doc"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Use PDF or DOCX.",
        )

    # Save to temp file for loaders that need a path
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        svc = IngestionService()
        chunks = svc.ingest_file(tmp_path, file.filename, strategy=strategy)
        n = vs.add_chunks(chunks)
        doc_id = chunks[0]["metadata"].get("filename", file.filename) if chunks else ""
        return IngestResponse(
            status="success",
            document_id=doc_id,
            chunks_created=n,
            filename=file.filename,
            message=f"Document ingéré avec succès: {n} chunks créés.",
        )
    except Exception as e:
        logger.exception(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


# ── Chat / RAG ─────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse, tags=["rag"])
async def chat(
    request: ChatRequest,
    agent: RAGAgent = Depends(get_rag_agent),
):
    """Run the full LangGraph RAG pipeline and return a French medical answer."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")

    try:
        result = agent.run(request.query, top_k=request.top_k)
        sources = [
            SourceDocument(
                content=doc["text"],
                metadata=doc.get("metadata", {}),
                score=doc.get("score", 0.0),
            )
            for doc in result["sources"]
        ]
        return ChatResponse(
            answer=result["answer"],
            sources=sources,
            rewritten_query=result["rewritten_query"],
            retrieval_scores=result["retrieval_scores"],
            latency_ms=result["latency_ms"],
        )
    except Exception as e:
        logger.exception(f"RAG pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Evaluation ─────────────────────────────────────────────────────────────────

@router.post("/eval/generate-dataset", tags=["eval"])
async def generate_dataset(
    n_samples: int = Query(20, ge=5, le=100),
    svc: EvalService = Depends(get_eval_service),
):
    """Auto-generate a golden QA dataset from ingested documents."""
    try:
        samples = svc.generate_golden_dataset(n_samples=n_samples)
        return {"status": "success", "samples_generated": len(samples), "samples": samples}
    except Exception as e:
        logger.exception(f"Dataset generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/eval/run", response_model=EvalRunResponse, tags=["eval"])
async def run_evaluation(
    request: EvalRunRequest,
    svc: EvalService = Depends(get_eval_service),
):
    """Run RAGAS evaluation on the golden dataset."""
    try:
        samples = svc.generate_golden_dataset(n_samples=request.sample_size)
        if not samples:
            raise HTTPException(
                status_code=400,
                detail="Aucun document ingéré. Ingérez d'abord des documents.",
            )
        result = svc.run_evaluation(samples)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/eval/history", tags=["eval"])
async def eval_history(svc: EvalService = Depends(get_eval_service)):
    """Return historical evaluation runs for the dashboard."""
    return svc.load_history()
