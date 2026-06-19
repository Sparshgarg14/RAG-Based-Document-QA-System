"""
eval/evaluator.py

Runs RAGAS evaluation on a test dataset.
This is the part that makes this project stand out in interviews.

The 4 metrics explained:
  - faithfulness:       Is the answer supported by the retrieved context?
                        (catches hallucinations)
  - answer_relevancy:   Does the answer actually address the question?
                        (catches off-topic answers)
  - context_precision:  Are the retrieved chunks relevant to the question?
                        (measures retriever precision)
  - context_recall:     Did retrieval find all the needed information?
                        (measures retriever coverage)
"""

from dataclasses import dataclass
from typing import List, Dict, Any

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from loguru import logger


@dataclass
class EvalSample:
    """One row in the eval dataset."""
    question: str
    answer: str                   # generated answer
    contexts: List[str]           # retrieved chunk texts
    ground_truth: str             # reference answer (from your test set)


@dataclass
class EvalResult:
    scores: Dict[str, float]
    per_sample_df: pd.DataFrame

    def summary(self) -> str:
        lines = ["RAGAS Evaluation Results", "=" * 40]
        for metric, score in self.scores.items():
            bar = "█" * int(score * 20)
            lines.append(f"{metric:<22} {score:.3f}  {bar}")
        lines.append("=" * 40)
        return "\n".join(lines)


class RAGEvaluator:
    """
    Wraps RAGAS to evaluate retrieval + generation quality.

    Usage:
        evaluator = RAGEvaluator()
        samples = [
            EvalSample(
                question="What is RAG?",
                answer="RAG stands for Retrieval Augmented Generation...",
                contexts=["RAG combines retrieval with LLM generation..."],
                ground_truth="RAG is a technique that retrieves relevant documents..."
            )
        ]
        result = evaluator.evaluate(samples)
        print(result.summary())
    """

    METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

    def evaluate(self, samples: List[EvalSample]) -> EvalResult:
        if not samples:
            raise ValueError("No samples provided for evaluation.")

        logger.info(f"Evaluating {len(samples)} samples with RAGAS...")

        dataset = Dataset.from_dict({
            "question":    [s.question for s in samples],
            "answer":      [s.answer for s in samples],
            "contexts":    [s.contexts for s in samples],
            "ground_truth":[s.ground_truth for s in samples],
        })

        result = evaluate(dataset, metrics=self.METRICS)
        df = result.to_pandas()

        scores = {
            "faithfulness":      float(df["faithfulness"].mean()),
            "answer_relevancy":  float(df["answer_relevancy"].mean()),
            "context_precision": float(df["context_precision"].mean()),
            "context_recall":    float(df["context_recall"].mean()),
        }

        logger.info("Evaluation complete.")
        return EvalResult(scores=scores, per_sample_df=df)

    def save_results(self, result: EvalResult, path: str = "./data/eval_results.csv") -> None:
        result.per_sample_df.to_csv(path, index=False)
        logger.info(f"Per-sample results saved to {path}")
