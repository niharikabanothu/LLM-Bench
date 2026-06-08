"""
LLM-Bench - Core Evaluator
Generates responses from multiple LLM models and scores them.
"""

from openai import OpenAI
from dotenv import load_dotenv
import os
import time
from dataclasses import dataclass

load_dotenv()


@dataclass
class EvalResult:
    model: str
    prompt_id: str
    category: str
    prompt: str
    response: str
    ground_truth: str
    latency_ms: float


class LLMEvaluator:
    """
    Evaluates multiple LLMs on benchmark tasks.
    Supports OpenAI models (GPT-3.5, GPT-4, etc.)
    """

    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        models_env = os.getenv("MODELS", "gpt-3.5-turbo,gpt-4o-mini")
        self.models = [m.strip() for m in models_env.split(",")]

    def generate(self, model: str, prompt: str) -> tuple[str, float]:
        """
        Generate response from a model and measure latency.

        Returns:
            (response_text, latency_ms)
        """
        start = time.time()
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful and precise assistant. Answer clearly and concisely."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        latency = (time.time() - start) * 1000
        return response.choices[0].message.content.strip(), round(latency, 2)

    def evaluate_dataset(self, dataset: dict) -> list[EvalResult]:
        """
        Evaluate all models on all categories in the dataset.

        Args:
            dataset: dict with keys as categories, values as list of samples

        Returns:
            List of EvalResult
        """
        results = []
        all_samples = []

        for category, samples in dataset.items():
            for sample in samples:
                all_samples.append((category, sample))

        total = len(all_samples) * len(self.models)
        done = 0

        for model in self.models:
            print(f"\n  Evaluating model: {model}")
            for category, sample in all_samples:
                print(f"    [{done+1}/{total}] {category} - {sample['id']}")
                response, latency = self.generate(model, sample["prompt"])
                results.append(EvalResult(
                    model=model,
                    prompt_id=sample["id"],
                    category=category,
                    prompt=sample["prompt"],
                    response=response,
                    ground_truth=sample["ground_truth"],
                    latency_ms=latency
                ))
                done += 1

        return results
