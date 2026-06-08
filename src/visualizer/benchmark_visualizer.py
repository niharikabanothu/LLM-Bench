"""
LLM-Bench - Visualizer
Generates comparison charts and reports for benchmark results.
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import pandas as pd
import numpy as np
import os


class BenchmarkVisualizer:
    """Generates visual reports from benchmark results."""

    def __init__(self, output_dir: str = "data/results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def plot_model_comparison(self, summary: dict, save_path: str = None) -> str:
        """Bar chart comparing models across categories."""
        models = list(summary.keys())
        categories = ["reasoning", "factuality", "math", "overall"]

        data = []
        for model in models:
            for cat in categories:
                score = summary[model].get(cat, 0)
                data.append({"Model": model, "Category": cat.capitalize(), "Score": score})

        df = pd.DataFrame(data)

        fig, ax = plt.subplots(figsize=(12, 6))
        bar_width = 0.2
        x = np.arange(len(categories))

        for i, model in enumerate(models):
            model_data = df[df["Model"] == model]["Score"].values
            ax.bar(x + i * bar_width, model_data, bar_width, label=model, alpha=0.85)

        ax.set_xlabel("Category", fontsize=12)
        ax.set_ylabel("Composite Score", fontsize=12)
        ax.set_title("LLM-Bench: Model Performance Comparison", fontsize=14, fontweight="bold")
        ax.set_xticks(x + bar_width * (len(models) - 1) / 2)
        ax.set_xticklabels([c.capitalize() for c in categories])
        ax.legend()
        ax.set_ylim(0, 1.0)

        path = save_path or os.path.join(self.output_dir, "model_comparison.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    def plot_latency_comparison(self, scored_results: list[dict], save_path: str = None) -> str:
        """Box plot comparing latency across models."""
        df = pd.DataFrame(scored_results)

        fig, ax = plt.subplots(figsize=(10, 5))
        df.boxplot(column="latency_ms", by="model", ax=ax)
        ax.set_title("LLM-Bench: Response Latency by Model (ms)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Model")
        ax.set_ylabel("Latency (ms)")
        plt.suptitle("")

        path = save_path or os.path.join(self.output_dir, "latency_comparison.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    def plot_heatmap(self, summary: dict, save_path: str = None) -> str:
        """Heatmap of model scores per category."""
        models = list(summary.keys())
        categories = ["reasoning", "factuality", "math"]

        matrix = []
        for model in models:
            row = [summary[model].get(cat, 0) for cat in categories]
            matrix.append(row)

        df = pd.DataFrame(matrix, index=models, columns=[c.capitalize() for c in categories])

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.heatmap(df, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
                    linewidths=0.5, vmin=0, vmax=1)
        ax.set_title("LLM-Bench: Score Heatmap", fontsize=13, fontweight="bold")

        path = save_path or os.path.join(self.output_dir, "score_heatmap.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    def generate_all(self, summary: dict, scored_results: list[dict]) -> list[str]:
        """Generate all visualizations and return paths."""
        paths = []
        paths.append(self.plot_model_comparison(summary))
        paths.append(self.plot_latency_comparison(scored_results))
        paths.append(self.plot_heatmap(summary))
        return paths
