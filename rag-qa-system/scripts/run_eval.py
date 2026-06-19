"""
scripts/run_eval.py

Runs RAGAS evaluation against a test dataset.
Prints a metrics summary and saves per-sample CSV.

Usage:
    python scripts/run_eval.py --test-file ./data/eval_dataset.json

Test dataset format (JSON):
    [
      {
        "question": "What is the capital of France?",
        "ground_truth": "The capital of France is Paris."
      },
      ...
    ]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
from loguru import logger

from src.rag_pipeline import RAGPipeline
from src.eval.evaluator import RAGEvaluator, EvalSample

load_dotenv()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True, help="Path to JSON eval dataset")
    parser.add_argument("--output", default="./data/eval_results.csv")
    args = parser.parse_args()

    # Load test questions
    with open(args.test_file) as f:
        test_data = json.load(f)
    logger.info(f"Loaded {len(test_data)} test samples from {args.test_file}")

    # Load the RAG pipeline
    pipeline = RAGPipeline(use_query_rewriter=False)  # keep eval deterministic
    pipeline.load()

    # Run pipeline on each question, collect samples
    samples = []
    for item in test_data:
        question = item["question"]
        ground_truth = item["ground_truth"]

        logger.info(f"Q: {question}")
        response = pipeline.ask(question)

        samples.append(EvalSample(
            question=question,
            answer=response.answer,
            contexts=[doc.page_content for doc in response.source_documents],
            ground_truth=ground_truth,
        ))

    # Run RAGAS
    evaluator = RAGEvaluator()
    result = evaluator.evaluate(samples)

    # Print summary
    print("\n" + result.summary())

    # Save per-sample CSV
    evaluator.save_results(result, args.output)
    logger.info(f"Full results saved to {args.output}")


if __name__ == "__main__":
    main()
