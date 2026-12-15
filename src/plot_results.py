"""Figure 7: first RQ1 result, NDCG@10 of the C1 baselines on the three target sets."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import dataset_stats  # noqa: F401  (applies the shared figure style)
from config import FIGURES, RESULTS

COLORS = {"MostPop": "#257de0", "DecayPop": "#f47230", "iALS": "#00b894"}   # validated slots 1-3


def main() -> None:
    b = RESULTS / "baselines"
    df = pl.concat([pl.read_csv(b / "popularity_C1.csv").drop("users"),
                    pl.read_csv(b / "ials_C1.csv").drop("users")], how="diagonal")
    sets = ["T-all", "T-org", "T-rec"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.26
    for j, model in enumerate(COLORS):
        vals = [df.filter((pl.col("model") == model) & (pl.col("target_set") == s))["NDCG@10"][0] for s in sets]
        x = np.arange(len(sets)) + (j - 1) * (width + 0.01)
        ax.bar(x, vals, width, color=COLORS[model], label=model)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.0007, f"{v:.3f}", ha="center", fontsize=8, color="#333333")
    ax.set_xticks(range(len(sets)), ["All test listens\n(T-all)", "Organic listens\n(T-org)",
                                     "Recommendation-driven\nlistens (T-rec)"])
    ax.set(ylabel="NDCG@10", title="iALS's lead over popularity is much smaller on organic targets")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=3)
    ax.set_ylim(0, 0.045)
    fig.text(0.01, 0.01, "Training condition C1 (all Listen+). Random scores ~0.0001 on all sets. "
             "Target sets have different users; compare models within a set.", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "fig7_rq1_first_results.png")


if __name__ == "__main__":
    main()
