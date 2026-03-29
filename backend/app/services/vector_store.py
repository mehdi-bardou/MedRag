import uuid
import logging
from typing import Optional

from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    ScoredPoint,
)
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
import nltk

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Download NLTK tokenizer data quietly
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)


class VectorStoreService:
    """
    Manages the Qdrant collection and provides:
      - Dense retrieval via fastembed (BAAI/bge-m3, multilingual)
      - Sparse retrieval via BM25 (French-tokenised)
      - Hybrid fusion with Reciprocal Rank Fusion (RRF)
    """

    def __init__(self):
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )
        self.async_client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )
        self.collection_name = settings.collection_name
        self.embedding_model = TextEmbedding(model_name=settings.embedding_model)
        self._vector_size: Optional[int] = None
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: list[dict] = []

    # ── Setup ──────────────────────────────────────────────────────────────────

    def _get_vector_size(self) -> int:
        if self._vector_size is None:
            sample = list(self.embedding_model.embed(["test"]))[0]
            self._vector_size = len(sample)
        return self._vector_size

    def ensure_collection(self) -> None:
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self._get_vector_size(),
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Collection '{self.collection_name}' created.")
        else:
            logger.info(f"Collection '{self.collection_name}' already exists.")

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[dict]) -> int:
        """
        chunks: list of {"text": str, "metadata": dict}
        Returns number of points upserted.
        """
        texts = [c["text"] for c in chunks]
        embeddings = list(self.embedding_model.embed(texts))

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=emb.tolist(),
                payload={
                    "text": chunk["text"],
                    **chunk["metadata"],
                },
            )
            for emb, chunk in zip(embeddings, chunks)
        ]

        self.client.upsert(collection_name=self.collection_name, points=points)
        self._rebuild_bm25()
        logger.info(f"Upserted {len(points)} chunks.")
        return len(points)

    # ── BM25 ───────────────────────────────────────────────────────────────────

    def _rebuild_bm25(self) -> None:
        """Reload all docs from Qdrant and rebuild the BM25 index."""
        scroll_result = self.client.scroll(
            collection_name=self.collection_name,
            limit=10_000,
            with_payload=True,
            with_vectors=False,
        )
        self._bm25_docs = [p.payload for p in scroll_result[0]]
        tokenised = [
            nltk.word_tokenize(doc.get("text", "").lower(), language="french")
            for doc in self._bm25_docs
        ]
        self._bm25 = BM25Okapi(tokenised)

    def _bm25_search(self, query: str, top_k: int) -> list[dict]:
        if self._bm25 is None or not self._bm25_docs:
            self._rebuild_bm25()
        if not self._bm25_docs:
            return []
        tokens = nltk.word_tokenize(query.lower(), language="french")
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]
        return [
            {"payload": self._bm25_docs[i], "score": float(s)}
            for i, s in ranked
        ]

    # ── Dense retrieval ────────────────────────────────────────────────────────

    def _dense_search(self, query: str, top_k: int) -> list[ScoredPoint]:
        embedding = list(self.embedding_model.embed([query]))[0]
        return self.client.search(
            collection_name=self.collection_name,
            query_vector=embedding.tolist(),
            limit=top_k,
            with_payload=True,
        )

    # ── Hybrid (RRF) ──────────────────────────────────────────────────────────

    def hybrid_search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Reciprocal Rank Fusion of dense + BM25 results.
        Returns list of {"text", "metadata", "score", "source"}.
        """
        dense_results = self._dense_search(query, top_k * 2)
        bm25_results = self._bm25_search(query, top_k * 2)

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, dict] = {}
        k = 60  # RRF constant

        for rank, hit in enumerate(dense_results):
            doc_id = str(hit.id)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
            doc_map[doc_id] = {"text": hit.payload.get("text", ""), "metadata": hit.payload}

        for rank, hit in enumerate(bm25_results):
            # BM25 doesn't have persistent IDs — use text hash as key
            doc_id = "bm25_" + str(hash(hit["payload"].get("text", "")))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
            doc_map[doc_id] = {"text": hit["payload"].get("text", ""), "metadata": hit["payload"]}

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {
                "text": doc_map[doc_id]["text"],
                "metadata": doc_map[doc_id]["metadata"],
                "score": score,
            }
            for doc_id, score in ranked
            if doc_id in doc_map
        ]

    # ── Collection info ────────────────────────────────────────────────────────

    def get_collection_info(self) -> dict:
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "vectors_count": info.vectors_count or 0,
            "status": str(info.status),
        }