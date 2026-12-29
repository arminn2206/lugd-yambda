"""Generate RQ1 figures: accuracy bar chart + same-user crossover plot.

Reads:
  results/baselines/*_C1.csv                  (one per model: MostPop, DecayPop, iALS, ItemKNN, BPR)
  results/baselines/rq1_paired_same_users.csv (organic-minus-rec crossover, all 5 models)

Writes:
  results/figures/rq1_accuracy_by_target_set.png
  results/figures/rq1_same_user_crossover.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from config import RESULTS

OUT = RESULTS / "baselines"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)


# ---- Model classes and colors ----

MODEL_CLASS = {
    "MostPop":   "popularity",
    "DecayPop":  "popularity",
    "iALS":      "factorisation",
    "BPR":       "factorisation",
    "ItemKNN":   "neighbourhood",
}
COLORS = {
    "MostPop":  "#bdbdbd",   # light grey — popularity
    "DecayPop": "#636363",   # dark grey — popularity
    "iALS":     "#6baed6",   # light blue — factorisation
    "BPR":      "#08519c",   # dark blue — factorisation
    "ItemKNN":  "#ff7f0e",   # orange — neighbourhood
}
# Fixed order for legend readability: popularity, factorisation, neighbourhood
MODEL_ORDER = ["MostPop", "DecayPop", "iALS", "BPR", "ItemKNN"]

MODEL_ALIASES = {
    "mostpop": "MostPop", "most_pop": "MostPop", "most_popular": "MostPop", "pop": "MostPop",
    "decaypop": "DecayPop", "decay_pop": "DecayPop", "decay_popular": "DecayPop", "decay": "DecayPop",
    "ials": "iALS", "als": "iALS",
    "bpr": "BPR",
    "itemknn": "ItemKNN", "item_knn": "ItemKNN", "knn": "ItemKNN",
}

def _norm(name: str) -> str:
    key = name.strip().lower()
    return MODEL_ALIASES.get(key, name)


# ---- Figure 1: accuracy bar chart, per target set ----

def accuracy_bar_chart():
    # Find all C1 CSVs in results/baselines/
    csvs = sorted(OUT.glob("*_C1.csv"))
    # Drop the non-baseline files if any (e.g. rq1_*_vs_*.csv don't match _C1 but just in case)
    csvs = [f for f in csvs if not f.name.startswith("rq1_")]
    print("Found accuracy CSVs:", [f.name for f in csvs])

    frames = []
    for f in csvs:
        df = pl.read_csv(f)
        df = df.with_columns(pl.col("model").map_elements(_norm, return_dtype=pl.String).alias("model"))
        frames.append(df)
    acc = pl.concat(frames)
    print("Models found after normalization:", sorted(acc["model"].unique().to_list()))
    acc = acc.filter(pl.col("model").is_in(MODEL_ORDER))

    target_sets = ["T-all", "T-org", "T-rec"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

    for ax, metric in zip(axes, ["NDCG@10", "NDCG@100"]):
        n_models = len(MODEL_ORDER)
        width = 0.15
        x_base = np.arange(len(target_sets))

        for i, model in enumerate(MODEL_ORDER):
            vals = []
            for t in target_sets:
                row = acc.filter((pl.col("model") == model) & (pl.col("target_set") == t))
                vals.append(float(row[metric][0]) if len(row) else 0.0)
            offset = (i - (n_models - 1) / 2) * width
            ax.bar(
                x_base + offset,
                vals,
                width=width,
                label=model,
                color=COLORS[model],
                edgecolor="white",
                linewidth=0.5,
            )

        ax.set_xticks(x_base)
        ax.set_xticklabels(target_sets)
        ax.set_ylabel(metric)
        ax.set_title(f"RQ1: {metric} by target set (condition C1)")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)

    # One shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=9)
    fig.suptitle("The ranking flips across target provenance "
                 "(neighbourhood/popularity prefer organic, factorisation prefers rec)",
                 fontsize=11, y=1.08)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(FIG / "rq1_accuracy_by_target_set.png", dpi=150, bbox_inches="tight")
    print(f"Saved {FIG / 'rq1_accuracy_by_target_set.png'}")
    plt.close(fig)


# ---- Figure 2: same-user crossover (organic minus rec, with CI) ----

def crossover_plot():
    cross = pl.read_csv(OUT / "rq1_paired_same_users.csv")
    print("Crossover models:", cross["model"].unique().to_list())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, metric in zip(axes, ["NDCG@10", "NDCG@100"]):
        sub = cross.filter(pl.col("metric") == metric)
        # Sort by diff for a clean horizontal layout
        sub = sub.sort("diff_org_minus_rec")
        models = sub["model"].to_list()
        diffs = sub["diff_org_minus_rec"].to_numpy()
        lows = sub["ci95_low"].to_numpy()
        highs = sub["ci95_high"].to_numpy()

        y_pos = np.arange(len(models))
        colors = [COLORS[m] for m in models]

        ax.barh(y_pos, diffs, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.errorbar(
            diffs, y_pos,
            xerr=[diffs - lows, highs - diffs],
            fmt="none", ecolor="black", capsize=4, linewidth=1.5,
        )
        ax.axvline(0, color="black", linewidth=0.9, linestyle="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(models)
        ax.set_xlabel(f"organic − recommendation-driven {metric}")
        ax.set_title(f"Same-user crossover (n = {int(sub['users'][0])}) — {metric}")
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)

    fig.suptitle("Same-user crossover: factorisation (blue) prefers rec targets; "
                 "neighbourhood/popularity (orange/grey) prefer organic",
                 fontsize=11, y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(FIG / "rq1_same_user_crossover.png", dpi=150, bbox_inches="tight")
    print(f"Saved {FIG / 'rq1_same_user_crossover.png'}")
    plt.close(fig)


if __name__ == "__main__":
    accuracy_bar_chart()
    crossover_plot()