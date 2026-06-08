"""
LLM-Bench - Main Benchmark Runner

Usage:
    python benchmark.py
    python benchmark.py --models gpt-3.5-turbo,gpt-4o-mini
"""

import argparse
import json
import os
import sys
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from evaluator.llm_evaluator import LLMEvaluator
from metrics.benchmark_scorer import BenchmarkScorer
from visualizer.benchmark_visualizer import BenchmarkVisualizer


def run_benchmark(models: list[str] = None):
    print("\n" + "="*60)
    print("  LLM-Bench: Comparative LLM Evaluation Framework")
    print("="*60)

    # Load dataset
    with open("data/prompts/benchmark_dataset.json") as file_handle:
        dataset = json.load(file_handle)

    total_samples = sum(len(v) for v in dataset.values())
    print(f"\n[1/4] Dataset loaded: {total_samples} samples across {len(dataset)} categories")

    # Initialize
    evaluator = LLMEvaluator()
    if models:
        evaluator.models = models

    scorer = BenchmarkScorer()
    visualizer = BenchmarkVisualizer()

    print(f"[1/4] Models to evaluate: {evaluator.models}")

    # Step 2: Generate responses
    print("\n[2/4] Generating LLM responses...")
    results = evaluator.evaluate_dataset(dataset)

    # Step 3: Score
    print("\n[3/4] Scoring responses...")
    scored = scorer.score_batch(results)
    summary = scorer.aggregate_by_model(scored)

    # Step 4: Visualize
    print("\n[4/4] Generating visualizations...")
    chart_paths = visualizer.generate_all(summary, scored)

    # Print results
    print("\n" + "="*60)
    print("  BENCHMARK RESULTS")
    print("="*60)
    for model, categories in summary.items():
        print(f"\n  Model: {model}")
        for cat, score in categories.items():
            print(f"    {cat:<15}: {score:.4f}")

    # Save CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("data/results", exist_ok=True)
    output_path = f"data/results/benchmark_{timestamp}.csv"
    pd.DataFrame(scored).to_csv(output_path, index=False)

    print(f"\n[Done] Results saved to: {output_path}")
    print(f"[Done] Charts saved to: data/results/")
    print("="*60)

    return summary, scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-Bench Evaluation")
    parser.add_argument("--models", type=str, help="Comma-separated model names")
    args = parser.parse_args()

    models = args.models.split(",") if args.models else None
    run_benchmark(models=models)
