"""
Empirical Complexity Benchmark
==============================
Times each algorithm on increasing sample sizes using time.perf_counter()
with pre-generated data so data generation overhead is excluded.

Usage:
    python benchmarks/benchmark.py
"""
import argparse
import os
import statistics
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

# make sure we can import mymllib from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mymllib as ml


def make_data(n: int, d: int = 20, task: str = "classify", seed: int = 42):
    """Generate synthetic data once per N outside the timed loop."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    if task == "classify":
        y = rng.integers(0, 2, size=n)
    else:
        y = X @ rng.standard_normal(d) + rng.standard_normal(n) * 0.1
    return X, y


def time_it(name: str, X_cls, y_cls, X_reg, y_reg, repeats: int = 3) -> float:
    """Measure median wall-clock seconds for fitting one algorithm."""

    def _run_once():
        if name == "Linear Regression":
            ml.Linear(method="normal").fit(X_reg, y_reg)
        elif name == "Logistic Regression":
            ml.Logistic(max_iter=50).fit(X_cls, y_cls)
        elif name == "SVM":
            ml.SVM(kernel="linear", max_iter=20).fit(X_cls, y_cls)
        elif name == "Decision Tree":
            ml.Tree(max_depth=5).fit(X_cls, y_cls)
        elif name == "KMeans":
            ml.KMeans(k=3, max_iter=20, seed=42).fit(X_reg)
        elif name == "PCA":
            ml.PCA(n_components=5).fit(X_reg)
        elif name == "Random Forest":
            ml.Forest(n_trees=10, max_depth=5, task="classify", seed=42).fit(X_cls, y_cls)
        elif name == "Naive Bayes":
            ml.GaussianNB().fit(X_cls, y_cls)
        elif name == "KNN":
            ml.KNN(k=3, task="classify").fit(X_cls, y_cls)
        elif name == "Gradient Boost":
            ml.GradientBoost(n_rounds=10, max_depth=3, task="classify").fit(X_cls, y_cls)
        elif name == "XGBoost":
            ml.XGBoost(n_rounds=10, max_depth=3, task="classify").fit(X_cls, y_cls)
        elif name == "DBSCAN":
            ml.DBSCAN(eps=3.5, min_samples=5).fit(X_reg)

    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        try:
            _run_once()
        except Exception as e:
            print(f"  Warning: {name} failed at n={len(X_cls)}: {e}")
            return 0.0
        timings.append(time.perf_counter() - t0)

    return float(statistics.median(timings))


def main():
    parser = argparse.ArgumentParser(description="Empirical Complexity Benchmarks for mymllib")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[100, 200, 300, 400, 500],
        help="Sample sizes N to test (e.g. --sizes 100 300 500 1000)",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed runs per point (median reported)")
    args = parser.parse_args()
    sizes = sorted(args.sizes)

    print(f"Running complexity benchmarks on sizes: {sizes}\n")

    algos = [
        "Linear Regression",
        "Logistic Regression",
        "SVM",
        "Decision Tree",
        "KMeans",
        "PCA",
        "Random Forest",
        "Naive Bayes",
        "KNN",
        "Gradient Boost",
        "XGBoost",
        "DBSCAN",
    ]

    results = {a: [] for a in algos}

    for n in sizes:
        X_cls, y_cls = make_data(n, task="classify")
        X_reg, y_reg = make_data(n, task="regression")
        print(f"N = {n}")
        for a in algos:
            dt = time_it(a, X_cls, y_cls, X_reg, y_reg, repeats=args.repeats)
            print(f"  {a}: {dt:.5f}s")
            results[a].append(dt)
        print()

    plt.figure(figsize=(10, 6))
    for a, times in results.items():
        plt.plot(sizes, times, marker="o", label=a)

    plt.title("Empirical Complexity: Wall-Clock Time vs Sample Size")
    plt.xlabel("N (samples)")
    plt.ylabel("Time (seconds)")
    plt.yscale("log")
    plt.legend(fontsize=8)
    plt.grid(True, ls="--", alpha=0.5)
    plt.tight_layout()

    out = os.path.join(os.path.dirname(__file__), "complexity_plot.png")
    plt.savefig(out, dpi=150)
    print(f"Plot saved -> {out}")

    print(f"\nGrowth factors (N={sizes[0]} -> N={sizes[-1]}):")
    for a in algos:
        if results[a][0] > 0:
            g = results[a][-1] / (results[a][0] + 1e-9)
            print(f"  {a}: {g:.1f}x")


if __name__ == "__main__":
    main()
