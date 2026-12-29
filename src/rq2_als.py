"""RQ2: train iALS on each training condition, evaluate on T-all/T-org/T-rec.

Fair-comparison filter: only evaluate on test users with >=1 organic training event.
HP: fixed to C1-tuned values (Phase 1); per-condition tuning is a Phase 2 option.

Ranked .npy files are saved in the same format as the RQ1 baseline rankings so
rq2_compare.py (and the existing rq1_paired.py conventions) can consume them.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares

from config import KS, NUM_RANKED, PROCESSED
from metrics import evaluate

CONDITIONS = PROCESSED / "conditions"
OUT = Path("../results/rq2")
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


def train_als(m: sp.csr_matrix, args):
    model = AlternatingLeastSquares(
        factors=args.factors,
        regularization=args.regularization,
        alpha=args.alpha,
        iterations=args.iterations,
        random_state=args.seed,
        use_gpu=args.use_gpu,
    )
    model.fit(m, show_progress=False)
    return model


def rank_users(model, m, uids, items):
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


def filter_test(test: pl.DataFrame, keep: set, flag):
    sub = test.filter(pl.col("uid").is_in(list(keep)))
    if flag is not None:
        sub = sub.filter(pl.col("is_organic") == flag)
    return sub


def main():
    ap = argparse.ArgumentParser()
    # ---- HP: MUST match whatever Armin used for C1 iALS ----
    ap.add_argument("--factors",        type=int,   default=64)
    ap.add_argument("--regularization", type=float, default=0.01)
    ap.add_argument("--alpha",          type=float, default=10.0)
    ap.add_argument("--iterations",     type=int,   default=15)
    ap.add_argument("--seed",           type=int,   default=42)
    ap.add_argument("--use_gpu",        action="store_true")
    ap.add_argument("--conditions",     nargs="*",
                    help="Subset of condition names to run (default: all)")
    args = ap.parse_args()

    eligible = set(np.load(CONDITIONS / "eligible_test_users.npy").tolist())
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    print(f"eligible users: {len(eligible):,}")

    todo = CONDITIONS_TO_RUN
    if args.conditions:
        want = set(args.conditions)
        todo = [(n, f) for n, f in CONDITIONS_TO_RUN if n in want]

    all_rows = []
    for cond_name, fname in todo:
        print(f"\n=== {cond_name} ({fname}) ===", flush=True)
        t0 = time.time()
        df = pl.read_parquet(CONDITIONS / fname)
        m, uids, items = build_matrix(df)
        print(f"  matrix {m.shape}, nnz={m.nnz:,}, "
              f"mean weight={m.data.mean():.3f}", flush=True)

        model = train_als(m, args)
        print(f"  trained in {time.time() - t0:.1f}s", flush=True)

        ranked = rank_users(model, m, uids, items)

        # Save for rq2_compare.py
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

    pl.DataFrame(all_rows).write_csv(OUT / "rq2_als_results.csv")
    print(f"\nSaved {OUT / 'rq2_als_results.csv'}")

    with pl.Config(tbl_cols=12, float_precision=4, tbl_width_chars=220):
        print(pl.DataFrame(all_rows))


if __name__ == "__main__":
    main()