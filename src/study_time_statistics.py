"""Week 02 independent mini-lab: study-time statistics and gradient descent.

Run from the project root:
    python src/study_time_statistics.py
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Eight paired observations: synthetic example supplied in the assignment prompt.
STUDY_HOURS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
QUIZ_MARKS = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)


def describe(values: np.ndarray) -> dict[str, float]:
    """Return descriptive statistics using explicit population/sample conventions."""
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std_dev": float(np.std(values, ddof=0)),
        "sample_std_dev": float(np.std(values, ddof=1)),
    }


def safe_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation; return NaN when either vector has zero spread."""
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def gradient_descent(x: np.ndarray, y: np.ndarray, learning_rate: float,
                     iterations: int = 300) -> tuple[float, float, list[float]]:
    """Fit y = w*x + b by batch gradient descent and return loss history."""
    w, b = 0.0, 0.0
    n = len(x)
    losses = []
    for _ in range(iterations):
        predictions = w * x + b
        errors = predictions - y
        dw = (2.0 / n) * np.dot(errors, x)
        db = (2.0 / n) * np.sum(errors)
        w -= learning_rate * dw
        b -= learning_rate * db
        new_errors = (w * x + b) - y
        losses.append(float(np.mean(new_errors ** 2)))
    return w, b, losses


def write_csv() -> None:
    with (OUTPUT_DIR / "study_data.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["day", "study_hours", "quiz_marks"])
        writer.writerows(zip(range(1, 9), STUDY_HOURS, QUIZ_MARKS))


def main() -> None:
    print("WEEK 02 — STUDY-TIME STATISTICS")
    print("Study hours:", STUDY_HOURS.tolist())
    print("Quiz marks: ", QUIZ_MARKS.tolist())
    print("\nStudy-hour statistics:")
    stats = describe(STUDY_HOURS)
    for key, value in stats.items():
        print(f"  {key.replace('_', ' ')}: {value:.4f}")

    vector_a = np.array([1, 2, 3], dtype=float)
    vector_b = np.array([4, 5, 6], dtype=float)
    print(f"\nDot product {vector_a.tolist()} · {vector_b.tolist()} = {np.dot(vector_a, vector_b):.4f}")
    covariance = float(np.cov(STUDY_HOURS, QUIZ_MARKS, ddof=1)[0, 1])
    correlation = safe_correlation(STUDY_HOURS, QUIZ_MARKS)
    print(f"Sample covariance (hours, marks): {covariance:.4f}")
    print(f"Pearson correlation (hours, marks): {correlation:.4f}")

    # Standardize x and y so both learning rates are compared on a stable scale.
    x_mean, x_std = STUDY_HOURS.mean(), STUDY_HOURS.std()
    y_mean, y_std = QUIZ_MARKS.mean(), QUIZ_MARKS.std()
    x_scaled = (STUDY_HOURS - x_mean) / x_std
    y_scaled = (QUIZ_MARKS - y_mean) / y_std

    histories = {}
    print("\nGradient descent on standardized data (300 iterations):")
    for rate in (0.01, 0.1):
        w, b, losses = gradient_descent(x_scaled, y_scaled, rate)
        histories[rate] = losses
        print(f"  learning_rate={rate:.2f}: final_loss={losses[-1]:.8f}, w={w:.6f}, b={b:.6f}")

    plt.figure(figsize=(8, 5))
    for rate, losses in histories.items():
        plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (standardized scale)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plot_path = OUTPUT_DIR / "loss_vs_iteration.png"
    plt.savefig(plot_path, dpi=160)
    plt.close()

    # Outlier experiment: change the final study-hour value from 5 to 25.
    outlier_hours = STUDY_HOURS.copy()
    outlier_hours[-1] = 25.0
    normal_stats = describe(STUDY_HOURS)
    outlier_stats = describe(outlier_hours)
    print("\nOutlier experiment (last study-hour value: 5.0 -> 25.0):")
    for label, result in (("original", normal_stats), ("with_outlier", outlier_stats)):
        print(f"  {label}: mean={result['mean']:.4f}, median={result['median']:.4f}, "
              f"population_variance={result['population_variance']:.4f}")

    # Constant-vector edge case: correlation is undefined, not zero.
    constant = np.full(8, 5.0)
    constant_corr = safe_correlation(constant, QUIZ_MARKS)
    print("\nConstant-vector test:")
    print(f"  values={constant.tolist()}")
    print(f"  standard_deviation={np.std(constant):.4f}")
    print(f"  correlation_with_marks={'undefined (NaN: zero standard deviation)' if np.isnan(constant_corr) else constant_corr}")

    write_csv()
    print(f"\nSaved: {plot_path.relative_to(ROOT)}")
    print(f"Saved: {(OUTPUT_DIR / 'study_data.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
