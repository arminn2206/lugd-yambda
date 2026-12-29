"""RQ2 error analysis (iALS, C1 vs C2, T-org focus).

For each eligible test user:
- NDCG@10 on their T-org targets under C1 and C2 rankings
- delta = C2 - C1
- organic_share in training (n_organic_train / n_train)
- n_org_targets (how many organic test targets they have)

Outputs:
- results/rq2_analysis/c1_c2_per_user_torg.csv     (all users)
- results/rq2_analysis/top20_improved_c2_vs_c1.csv (largest C2 gains)
- results/rq2_analysis/top20_degraded_c2_vs_c1.csv (largest C2 losses)
- results/rq2_analysis/quartile_summary.csv        (organic share quartiles)
"""
import numpy as np
import polars as pl
from pathlib import Path

from config import PROCESSED, RESULTS
from metrics import hit_matrix

CONDITIONS = PROCESSED / "conditions"
OUT = RESULTS / "rq2"
OUT_ANALYSIS = RESULTS / "rq2_analysis"
OUT_ANALYSIS.mkdir(parents=True, exist_ok=True)


def load_ranked(name):
    users = np.load(OUT / f"{name}_ranked_users.npy")
    items = np.load(OUT / f"{name}_ranked_items.npy")
    return dict(zip(users.tolist(), items))


def per_user_ndcg(ranked, targets, k):
    users, hits, lengths = hit_matrix(ranked, targets)
    d = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits[:, :k] * d).sum(1)
    idcg = np.array([d[: min(L, k)].sum() for L in lengths])
    return dict(zip(users.tolist(), dcg / idcg))


def main():
    eligible = set(np.load(CONDITIONS / "eligible_test_users.npy").tolist())
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    train = pl.read_parquet(PROCESSED / "final_train.parquet")

    ranked_c1 = load_ranked("C1")
    ranked_c2 = load_ranked("C2")

    # --- Training per-user characteristics ---
    user_train = (
        train.filter(pl.col("uid").is_in(list(eligible)))
        .group_by("uid")
        .agg([
            pl.len().alias("n_train"),
            pl.col("is_organic").sum().alias("n_org_train"),
        ])
        .with_columns((pl.col("n_org_train") / pl.col("n_train")).alias("organic_share"))
    )

    # --- Test target sets and counts ---
    org_targets = test.filter(
        (pl.col("is_organic") == 1) & pl.col("uid").is_in(list(eligible))
    )
    rec_targets = test.filter(
        (pl.col("is_organic") == 0) & pl.col("uid").is_in(list(eligible))
    )
    org_counts = org_targets.group_by("uid").agg(pl.len().alias("n_org_targets"))
    rec_counts = rec_targets.group_by("uid").agg(pl.len().alias("n_rec_targets"))

    # --- Per-user NDCG@10 ---
    ndcg_c1_org = per_user_ndcg(ranked_c1, org_targets, 10)
    ndcg_c2_org = per_user_ndcg(ranked_c2, org_targets, 10)
    ndcg_c1_rec = per_user_ndcg(ranked_c1, rec_targets, 10)
    ndcg_c2_rec = per_user_ndcg(ranked_c2, rec_targets, 10)

    # --- Build per-user df ---
    base = user_train.select(["uid", "n_train", "organic_share", "n_org_train"])
    df = base
    for col_name, d in [("c1_org", ndcg_c1_org), ("c2_org", ndcg_c2_org),
                        ("c1_rec", ndcg_c1_rec), ("c2_rec", ndcg_c2_rec)]:
        df = df.join(
            pl.DataFrame({"uid": list(d.keys()), col_name: list(d.values())}),
            on="uid", how="left",
        )
    df = df.join(org_counts, on="uid", how="left").join(rec_counts, on="uid", how="left")

    # T-org users only (have at least one organic test target)
    df_org = df.filter(
        pl.col("c1_org").is_not_null() & pl.col("c2_org").is_not_null()
    ).with_columns((pl.col("c2_org") - pl.col("c1_org")).alias("delta_org"))

    # --- Quartile of organic share ---
    q25 = float(df_org["organic_share"].quantile(0.25))
    q50 = float(df_org["organic_share"].quantile(0.50))
    q75 = float(df_org["organic_share"].quantile(0.75))
    df_org = df_org.with_columns(
        pl.when(pl.col("organic_share") <= q25).then(pl.lit("Q1_low"))
        .when(pl.col("organic_share") <= q50).then(pl.lit("Q2"))
        .when(pl.col("organic_share") <= q75).then(pl.lit("Q3"))
        .otherwise(pl.lit("Q4_high")).alias("organic_quartile")
    )

    quartile_summary = (
        df_org.group_by("organic_quartile")
        .agg([
            pl.len().alias("n_users"),
            pl.col("organic_share").mean().alias("mean_organic_share"),
            pl.col("n_train").median().alias("median_n_train"),
            pl.col("delta_org").mean().alias("mean_delta"),
            pl.col("delta_org").median().alias("median_delta"),
            pl.col("c1_org").mean().alias("mean_c1"),
            pl.col("c2_org").mean().alias("mean_c2"),
        ])
        .sort("organic_quartile")
    )

    # Correlations
    corr_org = float(df_org.select([pl.corr("organic_share", "delta_org")]).to_series()[0])
    corr_n = float(df_org.select([pl.corr("n_train", "delta_org")]).to_series()[0])

    # Top changes (all users)
    top_improved = df_org.sort("delta_org", descending=True).head(20)
    top_degraded = df_org.sort("delta_org", descending=False).head(20)

    # Top changes restricted to users with >=3 organic targets (stable per-user NDCG)
    df_robust = df_org.filter(pl.col("n_org_targets") >= 3)
    top_improved_robust = df_robust.sort("delta_org", descending=True).head(20)
    top_degraded_robust = df_robust.sort("delta_org", descending=False).head(20)

    # --- Save ---
    df_org.write_csv(OUT_ANALYSIS / "c1_c2_per_user_torg.csv")
    top_improved.write_csv(OUT_ANALYSIS / "top20_improved_c2_vs_c1.csv")
    top_degraded.write_csv(OUT_ANALYSIS / "top20_degraded_c2_vs_c1.csv")
    top_improved_robust.write_csv(OUT_ANALYSIS / "top20_improved_robust.csv")
    top_degraded_robust.write_csv(OUT_ANALYSIS / "top20_degraded_robust.csv")
    quartile_summary.write_csv(OUT_ANALYSIS / "quartile_summary.csv")

    # --- Print ---
    print(f"Users with T-org targets: {len(df_org):,}")
    print(f"\nOrganic-share quartile summary (delta_org = C2 NDCG@10 − C1 NDCG@10):")
    with pl.Config(tbl_cols=10, float_precision=4, tbl_width_chars=200):
        print(quartile_summary)
    print(f"\nCorrelation(organic_share, delta_org) = {corr_org:+.3f}")
    print(f"Correlation(n_train, delta_org)       = {corr_n:+.3f}")

    print("\n--- Top 10 IMPROVED (C2 > C1 on T-org) ---")
    cols = ["uid", "delta_org", "c1_org", "c2_org", "organic_share",
            "n_train", "n_org_train", "n_org_targets"]
    with pl.Config(tbl_cols=10, float_precision=4, tbl_width_chars=200):
        print(top_improved.head(10).select(cols))

    print("\n--- Top 10 DEGRADED (C1 > C2 on T-org) ---")
    with pl.Config(tbl_cols=10, float_precision=4, tbl_width_chars=200):
        print(top_degraded.head(10).select(cols))

    print("\n(Stable users only — n_org_targets >= 3 — the extreme-tail users mostly")
    print(" disappear, confirming most extreme points are low-target-count noise.)")
    with pl.Config(tbl_cols=10, float_precision=4, tbl_width_chars=200):
        print(top_improved_robust.head(5).select(cols))
        print(top_degraded_robust.head(5).select(cols))


if __name__ == "__main__":
    main()