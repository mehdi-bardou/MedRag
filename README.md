# MedRAG-FR 🏥🤖

**Système de recherche médicale RAG en français avec évaluation RAGAS intégrée.**

Built with: LangGraph · FastAPI · Qdrant · React · RAGAS · LangSmith

---

## Architecture

```
medrag-fr/
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # FastAPI endpoints
│   │   ├── core/config.py         # Settings (pydantic-settings)
│   │   ├── models/schemas.py      # Pydantic models
│   │   ├── services/
│   │   │   ├── vector_store.py    # Qdrant + hybrid retrieval (dense + BM25)
│   │   │   ├── ingestion.py       # PDF/DOCX loader + semantic chunking
│   │   │   └── rag_agent.py       # LangGraph pipeline
│   │   └── eval/eval_service.py   # RAGAS evaluation + golden dataset gen
│   └── requirements.txt
└── frontend/
    └── src/
        ├── pages/
        │   ├── ChatPage.tsx        # RAG chat interface + sources panel
        │   ├── IngestPage.tsx      # Drag-and-drop document ingestion
        │   └── EvalPage.tsx        # RAGAS metrics dashboard + trends
        └── api/client.ts           # Typed API client
```

## RAG Pipeline (LangGraph)

```
User query
    │
    ▼
[rewrite_query] — HyDE: rewrites query using medical terminology
    │
    ▼
[retrieve] — Hybrid: dense (BAAI/bge-m3) + BM25, fused with RRF
    │
    ▼
[grade_docs] — LLM relevance filter + precision@k score
    │
    ▼
[generate] — LLaMA 3.1 70B via Groq, French medical prompt
    │
    ▼
Answer + sources + retrieval_scores + latency_ms
```

## Evaluation (RAGAS)

| Metric | What it measures |
|--------|-----------------|
| Faithfulness | Answer grounded in retrieved context? |
| Answer Relevancy | Answer addresses the question? |
| Context Precision | Retrieved contexts are relevant? |
| Context Recall | All needed info retrieved? |
| Answer Correctness | Answer matches ground truth? |

Golden dataset is **auto-generated** from ingested documents using the LLM — no manual annotation needed.

## Quick Start

### 1. Prerequisites

- Docker + Docker Compose
- Groq API key (free at console.groq.com)
- LangSmith API key (optional, free at smith.langchain.com)

### 2. Configure

```bash
cp backend/.env.example backend/.env
# Edit backend/.env — add your GROQ_API_KEY
```

### 3. Launch

```bash
docker compose up -d
```

Services:
- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- API docs: http://localhost:8000/docs
- Qdrant dashboard: http://localhost:6333/dashboard

### 4. Development (without Docker)

**Backend:**
```bash
cd backend
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # fill in your keys
uvicorn app.main:app --reload
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

**Qdrant (local):**
```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 5. Usage

1. **Ingest documents**: Go to Documents tab → drag PDF/DOCX medical docs
2. **Ask questions**: Go to Recherche tab → ask in French
3. **Evaluate**: Go to Évaluation tab → click "Lancer l'évaluation"

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/collection` | Vector store stats |
| POST | `/api/v1/ingest` | Upload + ingest document |
| POST | `/api/v1/chat` | RAG query |
| POST | `/api/v1/eval/generate-dataset` | Generate golden QA pairs |
| POST | `/api/v1/eval/run` | Run RAGAS evaluation |
| GET | `/api/v1/eval/history` | Evaluation history |

## Key Engineering Decisions

**Why BAAI/bge-m3?** Truly multilingual embedding model — strong on French medical text, runs locally via fastembed (no OpenAI embedding cost).

**Why hybrid retrieval?** BM25 catches exact medical terms (drug names, ICD codes) that dense embeddings can miss. RRF fusion gets the best of both.

**Why semantic chunking?** French medical documents have explicit section markers (Chapitre, Section, Article). Splitting on these preserves clinical context within each chunk.

**Why generate the golden dataset?** Manual annotation is expensive. LLM-generated QA pairs from ingested documents are good enough to track relative improvements across pipeline iterations — which is the real goal.
