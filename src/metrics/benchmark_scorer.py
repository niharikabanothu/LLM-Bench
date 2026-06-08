"""
LLM-Bench - Metrics Module
Scores LLM responses using multiple evaluation metrics:
- Semantic Similarity (cosine)
- ROUGE-L Score
- Exact Match
- Response Length
"""

from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re


class BenchmarkScorer:
    """
    Scores LLM responses against ground truth using multiple metrics.
    """

    def __init__(self):
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def semantic_similarity(self, response: str, ground_truth: str) -> float:
        """TF-IDF cosine similarity between response and ground truth."""
        try:
            vectorizer = TfidfVectorizer()
            tfidf = vectorizer.fit_transform([response, ground_truth])
            score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            return round(float(score), 4)
        except Exception:
            return 0.0

    def rouge_l(self, response: str, ground_truth: str) -> float:
        """ROUGE-L F1 score."""
        scores = self.rouge.score(ground_truth, response)
        return round(scores["rougeL"].fmeasure, 4)

    def exact_match(self, response: str, ground_truth: str) -> bool:
        """Normalized exact match."""
        def normalize(text):
            text = text.lower().strip()
            text = re.sub(r'\s+', ' ', text)
            text = re.sub(r'[^\w\s]', '', text)
            return text
        return normalize(response) == normalize(ground_truth)

    def composite_score(self, semantic: float, rouge: float) -> float:
        """Weighted composite score (semantic 60%, rouge 40%)."""
        return round(0.6 * semantic + 0.4 * rouge, 4)

    def score(self, response: str, ground_truth: str) -> dict:
        """
        Compute all metrics for a single response.

        Returns:
            dict with all metric scores
        """
        sem = self.semantic_similarity(response, ground_truth)
        rl = self.rouge_l(response, ground_truth)
        em = self.exact_match(response, ground_truth)
        comp = self.composite_score(sem, rl)

        return {
            "semantic_similarity": sem,
            "rouge_l": rl,
            "exact_match": em,
            "composite_score": comp,
            "response_length": len(response.split())
        }

    def score_batch(self, results: list) -> list[dict]:
        """Score a batch of EvalResults."""
        scored = []
        for result in results:
            metrics = self.score(result.response, result.ground_truth)
            scored.append({
                "model": result.model,
                "prompt_id": result.prompt_id,
                "category": result.category,
                "prompt": result.prompt,
                "response": result.response,
                "ground_truth": result.ground_truth,
                "latency_ms": result.latency_ms,
                **metrics
            })
        return scored

    def aggregate_by_model(self, scored_results: list[dict]) -> dict:
        """
        Aggregate scores by model and category.

        Returns:
            dict: model -> category -> avg metrics
        """
        from collections import defaultdict
        aggregated = defaultdict(lambda: defaultdict(list))

        for result in scored_results:
            model = result["model"]
            category = result["category"]
            aggregated[model][category].append(result["composite_score"])

        summary = {}
        for model, categories in aggregated.items():
            summary[model] = {}
            all_scores = []
            for category, scores in categories.items():
                avg = round(np.mean(scores), 4)
                summary[model][category] = avg
                all_scores.extend(scores)
            summary[model]["overall"] = round(np.mean(all_scores), 4)

        return summary
