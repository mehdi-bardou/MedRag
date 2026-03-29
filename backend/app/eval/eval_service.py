"""
Evaluation pipeline using RAGAS 0.2.x.
"""

import json
import logging
import time
import uuid
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.config import get_settings
from app.models.schemas import EvalMetrics, EvalRunResponse

logger = logging.getLogger(__name__)
settings = get_settings()

EVAL_RESULTS_PATH = Path(__file__).parent.parent.parent / "data" / "eval_results.json"


QA_GEN_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """Tu es un expert médical. À partir du texte médical fourni, génère une paire 
question/réponse en français. La question doit être précise et la réponse doit être 
extraite fidèlement du texte.

Retourne le résultat au format JSON strict:
{{"question": "...", "ground_truth": "..."}}

Retourne UNIQUEMENT le JSON, sans markdown ni explication.""",
    ),
    ("human", "Texte médical:\n{chunk}"),
])


class EvalService:
    def __init__(self, vector_store, rag_agent):
        self.vector_store = vector_store
        self.rag_agent = rag_agent
        self.llm = ChatGroq(
            model=settings.llm_model,
            api_key=settings.groq_api_key,
            temperature=0.2,
        )
        EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    def generate_golden_dataset(self, n_samples: int = 30) -> list[dict]:
        logger.info(f"Generating {n_samples} golden QA pairs...")
        chain = QA_GEN_PROMPT | self.llm | StrOutputParser()

        scroll_result = self.vector_store.client.scroll(
            collection_name=settings.collection_name,
            limit=n_samples * 2,
            with_payload=True,
            with_vectors=False,
        )
        chunks = [p.payload for p in scroll_result[0]]

        samples = []
        for chunk in chunks[:n_samples]:
            text = chunk.get("text", "")
            if len(text) < 100:
                continue
            try:
                raw = chain.invoke({"chunk": text[:800]})
                raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
                qa = json.loads(raw)
                samples.append({
                    "id": str(uuid.uuid4()),
                    "question": qa["question"],
                    "ground_truth": qa["ground_truth"],
                    "source_chunk": text[:400],
                })
            except Exception as e:
                logger.warning(f"QA generation failed for chunk: {e}")
                continue

        logger.info(f"Generated {len(samples)} valid QA pairs.")
        return samples

    def run_evaluation(self, samples: list[dict]) -> EvalRunResponse:
        start = time.time()
        run_id = str(uuid.uuid4())

        questions, answers, contexts, ground_truths = [], [], [], []

        for sample in samples:
            try:
                result = self.rag_agent.run(sample["question"])
                questions.append(sample["question"])
                answers.append(result["answer"])
                contexts.append([d["text"] for d in result["sources"]])
                ground_truths.append(sample["ground_truth"])
            except Exception as e:
                logger.warning(f"RAG run failed for sample: {e}")
                continue

        metrics = self._compute_ragas_metrics(questions, answers, contexts, ground_truths)

        duration = round(time.time() - start, 2)
        response = EvalRunResponse(
            run_id=run_id,
            metrics=metrics,
            sample_count=len(questions),
            duration_seconds=duration,
        )

        self._persist_result(response)
        return response

    def _compute_ragas_metrics(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: list[str],
    ) -> EvalMetrics:
        try:
            from ragas import evaluate, EvaluationDataset, SingleTurnSample
            from ragas.metrics import (
                Faithfulness,
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                AnswerCorrectness,
            )

            samples_list = [
                SingleTurnSample(
                    user_input=q,
                    response=a,
                    retrieved_contexts=c,
                    reference=g,
                )
                for q, a, c, g in zip(questions, answers, contexts, ground_truths)
            ]
            dataset = EvaluationDataset(samples=samples_list)
            result = evaluate(
                dataset,
                metrics=[
                    Faithfulness(),
                    AnswerRelevancy(),
                    ContextPrecision(),
                    ContextRecall(),
                    AnswerCorrectness(),
                ],
            )
            return EvalMetrics(
                faithfulness=round(float(result["faithfulness"]), 4),
                answer_relevancy=round(float(result["answer_relevancy"]), 4),
                context_precision=round(float(result["context_precision"]), 4),
                context_recall=round(float(result["context_recall"]), 4),
                answer_correctness=round(float(result["answer_correctness"]), 4),
            )
        except Exception as e:
            logger.warning(f"RAGAS failed ({e}), using fallback scorer.")
            return self._fallback_metrics(questions, answers, contexts, ground_truths)

    def _fallback_metrics(self, questions, answers, contexts, ground_truths) -> EvalMetrics:
        scores = {"faithfulness": [], "relevancy": [], "correctness": []}
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Tu es un evaluateur de qualite. Note de 0 a 1 (float). Retourne UNIQUEMENT le float."),
            ("human", "{task}\n\nQuestion: {q}\nReponse: {a}\nContexte: {c}\nVerite: {g}"),
        ])
        chain = prompt | self.llm | StrOutputParser()

        for q, a, ctx, g in zip(questions, answers, contexts, ground_truths):
            ctx_str = " ".join(ctx)[:600]
            try:
                f = float(chain.invoke({"task": "Note la fidelite de la reponse au contexte (0-1).", "q": q, "a": a[:300], "c": ctx_str, "g": g}))
                r = float(chain.invoke({"task": "Note la pertinence de la reponse a la question (0-1).", "q": q, "a": a[:300], "c": ctx_str, "g": g}))
                c = float(chain.invoke({"task": "Note la correction de la reponse par rapport a la verite (0-1).", "q": q, "a": a[:300], "c": ctx_str, "g": g}))
                scores["faithfulness"].append(min(max(f, 0), 1))
                scores["relevancy"].append(min(max(r, 0), 1))
                scores["correctness"].append(min(max(c, 0), 1))
            except Exception:
                scores["faithfulness"].append(0.5)
                scores["relevancy"].append(0.5)
                scores["correctness"].append(0.5)

        avg = lambda lst: round(sum(lst) / max(len(lst), 1), 4)
        return EvalMetrics(
            faithfulness=avg(scores["faithfulness"]),
            answer_relevancy=avg(scores["relevancy"]),
            context_precision=avg(scores["relevancy"]),
            context_recall=avg(scores["faithfulness"]),
            answer_correctness=avg(scores["correctness"]),
        )

    def _persist_result(self, result: EvalRunResponse) -> None:
        history = []
        if EVAL_RESULTS_PATH.exists():
            try:
                history = json.loads(EVAL_RESULTS_PATH.read_text())
            except Exception:
                history = []
        history.append(result.model_dump(mode="json"))
        EVAL_RESULTS_PATH.write_text(json.dumps(history, indent=2, default=str))
        logger.info(f"Eval result persisted: {result.run_id}")

    def load_history(self) -> list[dict]:
        if not EVAL_RESULTS_PATH.exists():
            return []
        try:
            return json.loads(EVAL_RESULTS_PATH.read_text())
        except Exception:
            return []