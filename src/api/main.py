"""
LLM-Bench - FastAPI Application
REST API for running benchmarks and retrieving results.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.llm_evaluator import LLMEvaluator
from metrics.benchmark_scorer import BenchmarkScorer
from visualizer.benchmark_visualizer import BenchmarkVisualizer

app = FastAPI(
    title="LLM-Bench API",
    description="Comparative Evaluation Framework for Large Language Models",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

evaluator = LLMEvaluator()
scorer = BenchmarkScorer()
visualizer = BenchmarkVisualizer()


class SingleEvalRequest(BaseModel):
    model: str
    prompt: str
    ground_truth: str
    category: Optional[str] = "general"


@app.get("/")
def root():
    return {
        "name": "LLM-Bench",
        "description": "Comparative LLM Evaluation Framework",
        "version": "1.0.0",
        "models_configured": evaluator.models
    }


@app.get("/health")
def health():
    return {"status": "healthy", "models": evaluator.models}


@app.post("/evaluate/single")
def evaluate_single(request: SingleEvalRequest):
    """Evaluate a single prompt on a specific model."""
    try:
        response, latency = evaluator.generate(request.model, request.prompt)
        metrics = scorer.score(response, request.ground_truth)
        return {
            "model": request.model,
            "prompt": request.prompt,
            "response": response,
            "ground_truth": request.ground_truth,
            "latency_ms": latency,
            **metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/evaluate/full")
def evaluate_full():
    """Run full benchmark evaluation on all models and dataset."""
    try:
        import json
        with open("data/prompts/benchmark_dataset.json") as file_handle:
            dataset = json.load(file_handle)

        results = evaluator.evaluate_dataset(dataset)
        scored = scorer.score_batch(results)
        summary = scorer.aggregate_by_model(scored)

        return {
            "summary": summary,
            "total_evaluations": len(scored),
            "models_evaluated": evaluator.models
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
