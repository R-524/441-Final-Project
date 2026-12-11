"""Summarize the frozen review-ranking run without fitting models."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results" / "review_ranking"
METHODS = ("random", "popularity", "content", "logistic_regression", "random_forest")
METRICS = ("hit@5", "ndcg@5", "mrr")


def main():
    with (RESULTS / "per_user.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    groups = {"All": rows, "Holdout": [r for r in rows if r["split"] == "holdout_test"]}
    with (RESULTS / "metric_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["group", "users", "method", *METRICS])
        for group, users in groups.items():
            for method in METHODS:
                values = [mean(float(r[f"{method}_{metric}"]) for r in users) for metric in METRICS]
                writer.writerow([group, len(users), method, *values])

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    labels = ["Neither", "Popularity only", "Forest only", "Both"]
    for ax, (group, users) in zip(axes, groups.items()):
        counts = [0] * 4
        for row in users:
            pop = float(row["popularity_hit@5"])
            forest = float(row["random_forest_hit@5"])
            if pop not in (0, 1) or forest not in (0, 1):
                raise ValueError("A tie crosses rank five. Use fractional hit analysis for this run.")
            counts[int(pop + 2 * forest)] += 1
        bars = ax.barh(labels, counts, color=["#8c969c", "#226680", "#d18338", "#538568"])
        ax.bar_label(bars, padding=4)
        ax.invert_yaxis()
        ax.set_xlim(0, max(counts) * 1.25)
        ax.set_xlabel("Users")
        ax.set_title(f"{group} (n = {len(users)})")
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Which method retrieved the positive review target in its top five?")
    fig.savefig(RESULTS / "top5_overlap.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
