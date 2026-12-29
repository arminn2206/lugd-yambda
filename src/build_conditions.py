"""Build training conditions C1-C4 for RQ2.

C1: all Listen+ training events (binary)
C2: organic-only Listen+ training events (binary)
C3: random subsample of C1 to size of C2, 3 seeds (binary)
C4: all events; rec-only (uid,item) pairs down-weighted to w in {0.25, 0.5}

All conditions aggregate to unique (uid, item_id) pairs with a weight column:
  weight = 1.0 for C1/C2/C3 and for organic pairs in C4
  weight = w  for rec-only pairs in C4

Also saves eligible_test_users.npy = test users with >=1 organic training event
(the "fair comparison" filter from the proposal, removes 136 of 4,599 users).
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

from config import PROCESSED

CONDITIONS = PROCESSED / "conditions"
CONDITIONS.mkdir(parents=True, exist_ok=True)


def aggregate_binary(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.select(["uid", "item_id"]).unique()
          .with_columns(pl.lit(1.0, dtype=pl.Float32).alias("weight"))
    )


def main():
    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    print(f"train: {len(train):,} events, {train['uid'].n_unique():,} users, "
          f"{train['item_id'].n_unique():,} items")
    print(f"test:  {len(test):,} events, {test['uid'].n_unique():,} users")

    # ---- Eligible users (fair comparison filter) ----
    organic_users = set(
        train.filter(pl.col("is_organic") == 1)["uid"].unique().to_list()
    )
    test_users = set(test["uid"].unique().to_list())
    eligible = np.array(sorted(test_users & organic_users), dtype=np.int64)
    np.save(CONDITIONS / "eligible_test_users.npy", eligible)
    print(f"eligible test users: {len(eligible):,} "
          f"(removed {len(test_users) - len(eligible):,})")

    # ---- C1 ----
    c1 = aggregate_binary(train)
    c1.write_parquet(CONDITIONS / "c1_all.parquet")
    print(f"C1: {len(c1):,} pairs")

    # ---- C2 ----
    train_org = train.filter(pl.col("is_organic") == 1)
    c2 = aggregate_binary(train_org)
    c2.write_parquet(CONDITIONS / "c2_organic.parquet")
    print(f"C2: {len(c2):,} pairs")

    # ---- C3 (3 seeds) ----
    n_c2 = len(c2)
    c1_np = c1.to_numpy()
    for seed in [0, 1, 2]:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(c1), size=n_c2, replace=False)
        c3 = pl.DataFrame({
            "uid": c1_np[idx, 0].astype(np.int64),
            "item_id": c1_np[idx, 1].astype(np.int64),
            "weight": c1_np[idx, 2].astype(np.float32),
        })
        c3.write_parquet(CONDITIONS / f"c3_seed{seed}.parquet")
        print(f"C3 seed {seed}: {len(c3):,} pairs")

    # ---- C4 (w = 0.25 and 0.5) ----
    organic_pairs = (
        train_org.select(["uid", "item_id"]).unique()
                 .with_columns(pl.lit(True).alias("has_organic"))
    )
    all_pairs = (
        train.select(["uid", "item_id"]).unique()
             .join(organic_pairs, on=["uid", "item_id"], how="left")
             .with_columns(pl.col("has_organic").fill_null(False))
    )
    for w in [0.25, 0.5]:
        c4 = all_pairs.with_columns(
            pl.when(pl.col("has_organic"))
              .then(1.0)
              .otherwise(w)
              .cast(pl.Float32)
              .alias("weight")
        ).select(["uid", "item_id", "weight"])
        tag = f"{int(round(w * 100)):03d}"
        c4.write_parquet(CONDITIONS / f"c4_w{tag}.parquet")
        n_org = c4.filter(pl.col("weight") == 1.0).height
        print(f"C4 w={w} (c4_w{tag}): {len(c4):,} pairs "
              f"({n_org:,} organic @1.0, {len(c4) - n_org:,} rec @{w})")

    # ---- Summary ----
    summary = {
        "eligible_users": int(len(eligible)),
        "removed_test_users": int(len(test_users) - len(eligible)),
        "c1_pairs": int(len(c1)),
        "c2_pairs": int(len(c2)),
        "c3_pairs": int(n_c2),
        "conditions": [
            "c1_all", "c2_organic",
            "c3_seed0", "c3_seed1", "c3_seed2",
            "c4_w025", "c4_w050",
        ],
    }
    (CONDITIONS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone. Conditions in {CONDITIONS}/")


if __name__ == "__main__":
    main()