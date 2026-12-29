"""RQ2 figures: accuracy bar chart + bootstrap forest plot.

Reads:
  results/rq2/rq2_als_results.csv
  results/rq2_itemknn/rq2_itemknn_results.csv
  results/rq2_bpr/rq2_bpr_results.csv
  results/rq2/rq2_bootstrap_ials.csv (or rq2_bootstrap.csv)
  results/rq2_itemknn/rq2_bootstrap_itemknn.csv
  results/rq2_bpr/rq2_bootstrap_bpr.csv

Writes:
  results/figures/rq2_accuracy_by_condition.png
  results/figures/rq2_bootstrap_forest.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Patch

from config import RESULTS

FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

MODELS = ["iALS", "ItemKNN", "BPR"]
MODEL_ORDER = {"iALS": 0, "ItemKNN": 1, "BPR": 2}
COLORS_MODEL = {"iALS": "#1f77b4", "ItemKNN": "#ff7f0e", "BPR": "#2ca02c"}

CONDITIONS = ["C1", "C2", "C3", "C4-w025", "C4-w050"]
COND_LABELS = {"C1": "C1 (all)", "C2": "C2 (organic)",
               "C3": "C3 (random, 3 seeds)", "C4-w025": "C4-w025",
               "C4-w050": "C4-w050"}
COLORS_COND = {"C1": "#1f77b4", "C2": "#2ca02c", "C3": "#7f7f7f",
               "C4-w025": "#ff7f0e", "C4-w050": "#d62728"}

TARGET_SETS = ["T-all", "T-org", "T-rec"]


def find_results_csv(model):
    candidates = {
        "iALS": [RESULTS / "rq2" / "rq2_als_results.csv",
                 RESULTS / "rq2" / "rq2_als_results_fixed.csv"],
        "ItemKNN": [RESULTS / "rq2_itemknn" / "rq2_itemknn_results.csv"],
        "BPR": [RESULTS / "rq2_bpr" / "rq2_bpr_results.csv"],
    }
    for p in candidates[model]:
        if p.exists():
            return p
    return None


def find_bootstrap_csv(model):
    candidates = {
        "iALS": [RESULTS / "rq2" / "rq2_bootstrap_ials.csv",
                 RESULTS / "rq2" / "rq2_bootstrap.csv"],
        "ItemKNN": [RESULTS / "rq2_itemknn" / "rq2_bootstrap_itemknn.csv"],
        "BPR": [RESULTS / "rq2_bpr" / "rq2_bootstrap_bpr.csv"],
    }
    for p in candidates[model]:
        if p.exists():
            return p
    return None


def accuracy_bar_chart(metric="NDCG@10"):
    frames = []
    for m in MODELS:
        p = find_results_csv(m)
        if p is None:
            print(f"  WARN: no results CSV for {m}")
            continue
        frames.append(pl.read_csv(p).with_columns(pl.lit(m).alias("model_name")))
    acc = pl.concat(frames)

    # Aggregate C3 (3 seeds) → mean + min/max for error bars
    acc_c3 = acc.filter(pl.col("condition").str.starts_with("C3-"))
    acc_c3_agg = (
        acc_c3.group_by(["model_name", "target_set"])
        .agg([
            pl.col(metric).mean().alias(metric),
            pl.col(metric).min().alias("lo"),
            pl.col(metric).max().alias("hi"),
        ])
        .with_columns(pl.lit("C3").alias("condition"))
    )
    acc_non_c3 = acc.filter(~pl.col("condition").str.starts_with("C3-"))
    acc_final = pl.concat([acc_non_c3, acc_c3_agg], how="diagonal_relaxed")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    width = 0.15
    x_base = np.arange(len(MODELS))

    for ax, ts in zip(axes, TARGET_SETS):
        for j, cond in enumerate(CONDITIONS):
            offset = (j - (len(CONDITIONS) - 1) / 2) * width
            for i, m in enumerate(MODELS):
                row = acc_final.filter(
                    (pl.col("model_name") == m)
                    & (pl.col("target_set") == ts)
                    & (pl.col("condition") == cond)
                )
                if len(row) == 0:
                    continue
                v = float(row[metric][0])
                ax.bar(x_base[i] + offset, v, width=width,
                       color=COLORS_COND[cond], edgecolor="white", linewidth=0.4)
                # C3 error bars (seed range)
                if cond == "C3":
                    lo = float(row["lo"][0])
                    hi = float(row["hi"][0])
                    ax.errorbar(x_base[i] + offset, v,
                                yerr=[[v - lo], [hi - v]],
                                fmt="none", ecolor="black",
                                capsize=2, linewidth=1)

        ax.set_xticks(x_base)
        ax.set_xticklabels(MODELS)
        ax.set_title(ts)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)
        if ts == "T-all":
            ax.set_ylabel(metric)

    legend = [Patch(facecolor=COLORS_COND[c], label=COND_LABELS[c]) for c in CONDITIONS]
    fig.legend(handles=legend, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=9)
    fig.suptitle(f"RQ2 accuracy: {metric} per condition × model × target set "
                 f"(C3 = mean of 3 seeds; error bar = seed range)",
                 y=1.08, fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_name = f"rq2_accuracy_by_condition_{metric.replace('@', '_')}"
    fig.savefig(FIG / f"{out_name}.png", dpi=150, bbox_inches="tight")
    print(f"Saved {FIG / (out_name + '.png')}")
    plt.close(fig)


def forest_plot():
    frames = []
    for m in MODELS:
        p = find_bootstrap_csv(m)
        if p is None or not p.exists():
            print(f"  WARN: no bootstrap CSV for {m}")
            continue
        df = pl.read_csv(p).with_columns(pl.lit(m).alias("model_name"))
        frames.append(df)
    if not frames:
        print("No bootstrap CSVs found.")
        return
    boot = pl.concat(frames)

    # Key comparisons only
    keep = [
        "Organic-only vs all (C2-C1)",
        "Size-matched control vs organic (C3-C2)",
        "Weighted 0.25 vs all (C4w025-C1)",
        "Weighted 0.25 vs organic-only (C4w025-C2)",
    ]
    boot = boot.filter(pl.col("comparison").is_in(keep))

    # Collapse C3 (3 seeds) → mean point, widest CI
    c3 = boot.filter(pl.col("comparison") == "Size-matched control vs organic (C3-C2)")
    if len(c3):
        c3_agg = (
            c3.group_by(["model_name", "target_set"])
            .agg([
                pl.col("point").mean().alias("point"),
                pl.col("ci_lo").min().alias("ci_lo"),
                pl.col("ci_hi").max().alias("ci_hi"),
            ])
            .with_columns(pl.lit("C3−C2 (mean 3 seeds)").alias("comp_short"))
        )
    else:
        c3_agg = pl.DataFrame()

    boot_other = boot.filter(
        pl.col("comparison") != "Size-matched control vs organic (C3-C2)"
    )
    boot_other = boot_other.with_columns(
        pl.col("comparison").replace({
            "Organic-only vs all (C2-C1)": "C2−C1",
            "Weighted 0.25 vs all (C4w025-C1)": "C4-w025−C1",
            "Weighted 0.25 vs organic-only (C4w025-C2)": "C4-w025−C2",
        }).alias("comp_short")
    )

    frames2 = [boot_other.select(["model_name", "target_set", "comp_short",
                                   "point", "ci_lo", "ci_hi"])]
    if len(c3_agg):
        frames2.append(c3_agg.select(["model_name", "target_set", "comp_short",
                                       "point", "ci_lo", "ci_hi"]))
    plot_df = pl.concat(frames2, how="diagonal_relaxed")

    comp_order = {
        "C2−C1": 0,
        "C3−C2 (mean 3 seeds)": 1,
        "C4-w025−C1": 2,
        "C4-w025−C2": 3,
    }
    plot_df = plot_df.with_columns([
        pl.col("comp_short").replace(comp_order).alias("comp_order"),
        pl.col("model_name").replace(MODEL_ORDER).alias("model_order"),
    ]).sort(["comp_order", "model_order"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharex=True)

    for ax, ts in zip(axes, TARGET_SETS):
        sub = plot_df.filter(pl.col("target_set") == ts)
        if len(sub) == 0:
            continue
        n = len(sub)
        y = np.arange(n)
        points = sub["point"].to_numpy()
        lo = sub["ci_lo"].to_numpy()
        hi = sub["ci_hi"].to_numpy()
        model_colors = [COLORS_MODEL[m] for m in sub["model_name"].to_list()]

        # Error bars only (no marker)
        ax.errorbar(
            points, y,
            xerr=[points - lo, hi - points],
            fmt="none", ecolor="black", capsize=3, linewidth=1.2,
        )
        # Filled markers coloured by model
        for yi, xi, mc in zip(y, points, model_colors):
            ax.plot(xi, yi, "o", markersize=8,
                    markerfacecolor=mc, markeredgecolor="black",
                    markeredgewidth=0.8, zorder=5)

        ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
        ax.set_yticks(y)
        labels = [f"{c} · {m}" for c, m in zip(sub["comp_short"].to_list(),
                                                sub["model_name"].to_list())]
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Δ NDCG@10 (point ± 95% CI)")
        ax.set_title(ts)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)

    # Legend: marker colour = model
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=COLORS_MODEL[m],
                          markeredgecolor="black",
                          markeredgewidth=0.8, markersize=9, label=m)
               for m in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=10)
    fig.suptitle("RQ2 bootstrap comparisons (95% CI). "
                 "Positive → first term in label better; negative → second.",
                 y=1.06, fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(FIG / "rq2_bootstrap_forest.png", dpi=150, bbox_inches="tight")
    print(f"Saved {FIG / 'rq2_bootstrap_forest.png'}")
    plt.close(fig)


if __name__ == "__main__":
    accuracy_bar_chart(metric="NDCG@10")
    accuracy_bar_chart(metric="NDCG@100")   # writes rq2_accuracy_by_condition.png (overwritten) — remove if you want @10 only
    forest_plot()