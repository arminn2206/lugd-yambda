"""RQ2: ItemKNN (item-based cosine) in conditions C1-C4.

Uses the condition file's weight column directly:
  C1/C2/C3 → binary (all weights 1.0)
  C4 → weighted (1.0 organic, 0.25 or 0.5 rec-only)

HP: hours=0 (best in itemknn_baseline tuning), same for all conditions.

NOTE: RQ1's ItemKNN C1 in itemknn_baseline.py used raw counts (pl.len()),
not binary. So RQ2's C1 for ItemKNN will differ from RQ1's C1. That is
expected and documented.
"""
import gc
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import polars as pl
import scipy.sparse as sp
from implicit.nearest_neighbours import CosineRecommender

from config import KS, NUM_RANKED, PROCESSED, RESULTS
from metrics import evaluate

CONDITIONS = PROCESSED / "conditions"
OUT = RESULTS / "rq2_itemknn"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_SETS = {"T-all": None, "T-org": 1, "T-rec": 0}

CONDITIONS_TO_RUN = [
    ("C1",      "c1_all.parquet"),
    ("C2",      "c2_organic.parquet"),
    ("C3-s0",   "c3_seed0.parquet"),
    ("C3-s1",   "c3_seed1.parquet"),
    ("C3-s2",   "c3_seed2.parquet"),
    ("C4-w025", "c4_w025.parquet"),
    ("C4-w050", "c4_w050.parquet"),
]


def build_matrix(df: pl.DataFrame):
    uids = np.sort(df["uid"].unique().to_numpy())
    items = np.sort(df["item_id"].unique().to_numpy())
    rows = np.searchsorted(uids, df["uid"].to_numpy())
    cols = np.searchsorted(items, df["item_id"].to_numpy())
    vals = df["weight"].to_numpy().astype(np.float32)
    m = sp.csr_matrix((vals, (rows, cols)), shape=(len(uids), len(items)))
    return m, uids, items


def fit(m):
    model = CosineRecommender(K=NUM_RANKED)
    try:
        model.fit(m, show_progress=False)
    except TypeError:
        model.fit(m)
    return model


def rank(model, m, uids, items):
    sentinel = int(items.max()) + 1
    out = {}
    n_short = 0
    for idx, u in enumerate(uids):
        ids, _ = model.recommend(
            idx, m[idx], N=NUM_RANKED, filter_already_liked_items=False
        )
        arr = items[ids]
        if len(arr) < NUM_RANKED:
            n_short += 1
            arr = np.concatenate(
                [arr, np.full(NUM_RANKED - len(arr), sentinel, dtype=arr.dtype)]
            )
        out[int(u)] = arr
    if n_short:
        print(f"  padded {n_short}/{len(uids)} users", flush=True)
    return out


def filter_test(test, eligible, flag):
    sub = test.filter(pl.col("uid").is_in(list(eligible)))
    if flag is not None:
        sub = sub.filter(pl.col("is_organic") == flag)
    return sub


def main():
    args = sys.argv[1:]
    only = set(args) if args else None

    eligible = set(np.load(CONDITIONS / "eligible_test_users.npy").tolist())
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    print(f"eligible users: {len(eligible):,}", flush=True)

    todo = CONDITIONS_TO_RUN
    if only:
        todo = [(n, f) for n, f in CONDITIONS_TO_RUN if n in only]

    all_rows = []
    for cond_name, fname in todo:
        print(f"\n=== {cond_name} ({fname}) ===", flush=True)
        t0 = time.time()
        df = pl.read_parquet(CONDITIONS / fname)
        m, uids, items = build_matrix(df)
        print(f"  matrix {m.shape}, nnz={m.nnz:,}, "
              f"mean weight={m.data.mean():.3f}", flush=True)

        model = fit(m)
        print(f"  trained in {time.time() - t0:.1f}s", flush=True)

        ranked = rank(model, m, uids, items)
        print(f"  ranked {len(ranked):,} users in {time.time() - t0:.1f}s",
              flush=True)

        np.save(OUT / f"{cond_name}_ranked_users.npy",
                np.array(sorted(ranked.keys()), dtype=np.int64))
        np.save(OUT / f"{cond_name}_ranked_items.npy",
                np.stack([ranked[u] for u in sorted(ranked.keys())]))

        ranked_users = set(ranked.keys())
        effective = eligible & ranked_users
        dropped = len(eligible) - len(effective)
        if dropped:
            print(f"  {dropped} eligible user(s) have no history in this "
                  f"condition; excluded from evaluation", flush=True)

        for set_name, flag in TARGET_SETS.items():
            sub = filter_test(test, effective, flag)
            res = evaluate(ranked, sub, len(items), KS)
            all_rows.append({
                "condition": cond_name,
                "target_set": set_name,
                "users": res.get("users", int(sub["uid"].n_unique())),
                "NDCG@10":      res.get("NDCG@10"),
                "NDCG@100":     res.get("NDCG@100"),
                "Recall@10":    res.get("Recall@10"),
                "Recall@100":   res.get("Recall@100"),
                "Coverage@10":  res.get("Coverage@10"),
                "Coverage@100": res.get("Coverage@100"),
            })
            print(f"  {set_name}: NDCG@10={res.get('NDCG@10'):.4f} "
                  f"NDCG@100={res.get('NDCG@100'):.4f}", flush=True)

        del model, m, ranked, uids, items
        gc.collect()

    csv_path = OUT / "rq2_itemknn_results.csv"
    if csv_path.exists() and only:
        existing = pl.read_csv(csv_path)
        existing = existing.filter(~pl.col("condition").is_in(list(only)))
        all_rows_df = pl.concat([existing, pl.DataFrame(all_rows)])
    else:
        all_rows_df = pl.DataFrame(all_rows)
    all_rows_df.write_csv(csv_path)
    print(f"\nSaved {csv_path}")

    with pl.Config(tbl_cols=12, float_precision=4, tbl_width_chars=220):
        print(pl.DataFrame(all_rows))


if __name__ == "__main__":
    main()