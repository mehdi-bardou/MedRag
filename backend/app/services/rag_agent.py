"""
LangGraph RAG Agent for MedRAG-FR.

Graph nodes:
  rewrite_query → retrieve → grade_docs → generate → (end)

The agent:
  1. Rewrites the user query using HyDE (Hypothetical Document Embeddings)
     to improve retrieval quality.
  2. Runs hybrid retrieval (dense + BM25 via RRF).
  3. Grades retrieved documents for relevance (filters noise).
  4. Generates the final French medical answer with Groq/LLaMA.
"""

import logging
import time
from typing import TypedDict, Annotated
import operator

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

from app.core.config import get_settings
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Graph state ───────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    query: str
    rewritten_query: str
    retrieved_docs: list[dict]
    graded_docs: list[dict]
    answer: str
    retrieval_scores: dict[str, float]
    latency_ms: float


# ── Prompts ───────────────────────────────────────────────────────────────────

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """Tu es un expert médical francophone. Ton rôle est d'améliorer une question 
médicale pour optimiser la recherche documentaire. 
Réécris la question de façon plus précise et complète, en utilisant la terminologie 
médicale appropriée en français. 
Retourne UNIQUEMENT la question réécrite, sans explication.""",
    ),
    ("human", "Question originale: {query}"),
])

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """Tu es un évaluateur de pertinence médicale. 
Évalue si le document suivant est pertinent pour répondre à la question.
Réponds uniquement par 'oui' ou 'non'.""",
    ),
    (
        "human",
        "Question: {query}\n\nDocument:\n{document}\n\nCe document est-il pertinent?",
    ),
])

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """Tu es un assistant médical expert francophone. Tu réponds aux questions 
médicales en te basant UNIQUEMENT sur les documents fournis comme contexte.

Règles importantes:
- Réponds toujours en français
- Cite les informations issues du contexte
- Si le contexte ne contient pas l'information, dis-le clairement
- N'invente jamais d'informations médicales
- Utilise un langage professionnel mais compréhensible
- Structure ta réponse clairement""",
    ),
    (
        "human",
        """Contexte médical:
{context}

Question: {query}

Réponds de manière précise et structurée en français:""",
    ),
])


# ── Agent class ───────────────────────────────────────────────────────────────

class RAGAgent:
    def __init__(self, vector_store: VectorStoreService):
        self.vector_store = vector_store
        self.llm = ChatGroq(
            model=settings.llm_model,
            api_key=settings.groq_api_key,
            temperature=0.1,
        )
        self.graph = self._build_graph()

    # ── Node implementations ───────────────────────────────────────────────────

    def _rewrite_query(self, state: RAGState) -> RAGState:
        """HyDE-style query rewriting for better retrieval."""
        chain = REWRITE_PROMPT | self.llm | StrOutputParser()
        try:
            rewritten = chain.invoke({"query": state["query"]})
            rewritten = rewritten.strip()
        except Exception as e:
            logger.warning(f"Query rewrite failed, using original: {e}")
            rewritten = state["query"]

        logger.info(f"Query rewritten: '{state['query']}' → '{rewritten}'")
        return {**state, "rewritten_query": rewritten}

    def _retrieve(self, state: RAGState) -> RAGState:
        """Hybrid retrieval using the rewritten query."""
        query = state.get("rewritten_query") or state["query"]
        docs = self.vector_store.hybrid_search(query, top_k=settings.top_k)
        logger.info(f"Retrieved {len(docs)} documents.")
        return {**state, "retrieved_docs": docs}

    def _grade_docs(self, state: RAGState) -> RAGState:
        """Filter retrieved documents for relevance."""
        chain = GRADE_PROMPT | self.llm | StrOutputParser()
        graded = []
        for doc in state["retrieved_docs"]:
            try:
                result = chain.invoke(
                    {"query": state["query"], "document": doc["text"][:600]}
                )
                if "oui" in result.lower():
                    graded.append(doc)
            except Exception as e:
                logger.warning(f"Grading failed for doc: {e}")
                graded.append(doc)  # include on failure

        # Fallback: if all filtered out, use original retrieved
        if not graded:
            graded = state["retrieved_docs"]

        # Compute basic retrieval scores
        precision = len(graded) / max(len(state["retrieved_docs"]), 1)
        scores = {
            "precision_at_k": round(precision, 3),
            "docs_retrieved": len(state["retrieved_docs"]),
            "docs_relevant": len(graded),
        }

        logger.info(f"Graded: {len(graded)}/{len(state['retrieved_docs'])} relevant.")
        return {**state, "graded_docs": graded, "retrieval_scores": scores}

    def _generate(self, state: RAGState) -> RAGState:
        """Generate the final answer using graded context."""
        context = "\n\n---\n\n".join(
            f"[Doc {i+1}] {doc['text']}"
            for i, doc in enumerate(state["graded_docs"])
        )
        chain = GENERATE_PROMPT | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "query": state["query"]})
        return {**state, "answer": answer.strip()}

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(RAGState)
        graph.add_node("rewrite_query", self._rewrite_query)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("grade_docs", self._grade_docs)
        graph.add_node("generate", self._generate)

        graph.set_entry_point("rewrite_query")
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("retrieve", "grade_docs")
        graph.add_edge("grade_docs", "generate")
        graph.add_edge("generate", END)

        return graph.compile()

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, query: str, top_k: int = 5) -> dict:
        """
        Run the full RAG pipeline and return a structured response dict.
        """
        start = time.time()
        initial_state: RAGState = {
            "query": query,
            "rewritten_query": "",
            "retrieved_docs": [],
            "graded_docs": [],
            "answer": "",
            "retrieval_scores": {},
            "latency_ms": 0.0,
        }

        final_state = self.graph.invoke(initial_state)
        latency_ms = round((time.time() - start) * 1000, 2)

        return {
            "answer": final_state["answer"],
            "sources": final_state["graded_docs"],
            "rewritten_query": final_state["rewritten_query"],
            "retrieval_scores": final_state["retrieval_scores"],
            "latency_ms": latency_ms,
        }
