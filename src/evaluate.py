"""Evaluation metrics for RAG pipeline: faithfulness, relevance, context precision."""

import json
import logging
import os
from dataclasses import dataclass

from openai import OpenAI

from .config import RAGConfig, get_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Results from evaluating a single QA pair."""

    question: str
    answer: str
    faithfulness: float  # 0-1: Is the answer supported by the context?
    relevance: float  # 0-1: Does the answer address the question?
    context_precision: float  # 0-1: Are the retrieved chunks relevant?


class RAGEvaluator:
    """Evaluate RAG pipeline outputs using LLM-as-judge."""

    def __init__(self, config: RAGConfig) -> None:
        self.client = OpenAI(api_key=config.api_key)
        self.model = config.chat_model

    def evaluate(
        self,
        question: str,
        answer: str,
        context_texts: list[str],
    ) -> EvaluationResult:
        """Evaluate a single QA pair against its context."""
        context = "\n---\n".join(context_texts)

        faithfulness = self._score_faithfulness(answer, context)
        relevance = self._score_relevance(question, answer)
        context_precision = self._score_context_precision(question, context_texts)

        return EvaluationResult(
            question=question,
            answer=answer,
            faithfulness=faithfulness,
            relevance=relevance,
            context_precision=context_precision,
        )

    def _score_faithfulness(self, answer: str, context: str) -> float:
        """Score whether the answer is faithfully grounded in the context."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rate from 0.0 to 1.0 whether the answer is fully supported by the context. "
                        "1.0 = every claim is supported. 0.0 = fabricated. "
                        "Reply with ONLY a decimal number."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
                },
            ],
            temperature=0.0,
        )
        return self._parse_score(response.choices[0].message.content or "0")

    def _score_relevance(self, question: str, answer: str) -> float:
        """Score how well the answer addresses the question."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rate from 0.0 to 1.0 whether the answer directly addresses the question. "
                        "1.0 = perfectly relevant. 0.0 = completely off-topic. "
                        "Reply with ONLY a decimal number."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nAnswer: {answer}",
                },
            ],
            temperature=0.0,
        )
        return self._parse_score(response.choices[0].message.content or "0")

    def _score_context_precision(self, question: str, context_texts: list[str]) -> float:
        """Score what fraction of retrieved chunks are relevant to the question."""
        if not context_texts:
            return 0.0

        relevant_count = 0
        for chunk in context_texts:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Is this text chunk relevant to the question? "
                            "Reply with ONLY 'yes' or 'no'."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nChunk: {chunk}",
                    },
                ],
                temperature=0.0,
            )
            if "yes" in (response.choices[0].message.content or "").lower():
                relevant_count += 1

        return relevant_count / len(context_texts)

    @staticmethod
    def _parse_score(text: str) -> float:
        """Parse a score from LLM response text."""
        import re

        match = re.search(r"([\d.]+)", text.strip())
        if match:
            score = float(match.group(1))
            return max(0.0, min(1.0, score))
        return 0.0


# Sample evaluation dataset
EVAL_DATASET = [
    {
        "question": "What is Retrieval-Augmented Generation?",
        "context": [
            "Retrieval-Augmented Generation (RAG) is a technique that combines information "
            "retrieval with text generation. It first retrieves relevant documents from a "
            "knowledge base, then uses those documents as context for a language model."
        ],
    },
    {
        "question": "What are the benefits of RAG?",
        "context": [
            "RAG reduces hallucination by grounding answers in real documents. It also allows "
            "updating knowledge without retraining the model."
        ],
    },
    {
        "question": "What are the challenges of chunking in RAG?",
        "context": [
            "Chunking strategy matters: too small chunks lose context, too large chunks add noise. "
            "Embedding quality directly affects retrieval quality."
        ],
    },
]


def main() -> None:
    """Run evaluation on sample dataset."""
    config = get_config()
    if not config.api_key:
        logger.error("OPENAI_API_KEY required for evaluation.")
        return

    evaluator = RAGEvaluator(config)

    results = []
    for item in EVAL_DATASET:
        # Simulate a simple answer
        answer = f"Based on the context: {item['context'][0][:200]}"
        result = evaluator.evaluate(item["question"], answer, item["context"])
        results.append(result)
        print(
            f"Q: {result.question}\n"
            f"  Faithfulness: {result.faithfulness:.2f}  "
            f"Relevance: {result.relevance:.2f}  "
            f"Context Precision: {result.context_precision:.2f}\n"
        )

    # Summary
    avg_faith = sum(r.faithfulness for r in results) / len(results)
    avg_rel = sum(r.relevance for r in results) / len(results)
    avg_cp = sum(r.context_precision for r in results) / len(results)
    print(f"Average — Faithfulness: {avg_faith:.2f}, Relevance: {avg_rel:.2f}, Context Precision: {avg_cp:.2f}")

    os.makedirs("evaluation_results", exist_ok=True)
    with open("evaluation_results/results.json", "w") as f:
        json.dump([
            {
                "question": r.question,
                "faithfulness": r.faithfulness,
                "relevance": r.relevance,
                "context_precision": r.context_precision,
            }
            for r in results
        ], f, indent=2)


if __name__ == "__main__":
    main()
