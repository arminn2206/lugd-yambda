"""Paired bootstrap comparisons across training conditions (RQ2).

Compares condition pairs on each target set, paired on the same eligible users.
Uses the ranked .npy files saved by rq2_als.py.
"""
from pathlib import Path
import numpy as np
import polars as pl

from config import PROCESSED, KS
from metrics import per_user_ndcg   # see note below

CONDITIONS = PROCESSED / "conditions"
OUT = Path("../results/rq2")

TARGET_SETS = {"T-all": None, "T-org": 1, "T-rec": 0}

COMPARISONS = [
    ("C2", "C1",      "Organic-only vs all (C2-C1)"),
    ("C3-s0", "C2",   "Size-matched control vs organic (C3-C2)"),
    ("C3-s1", "C2",   "Size-matched control vs organic (C3-C2)"),
    ("C3-s2", "C2",   "Size-matched control vs organic (C3-C2)"),
    ("C4-w025", "C1", "Weighted 0.25 vs all (C4w025-C1)"),
    ("C4-w050", "C1", "Weighted 0.50 vs all (C4w050-C1)"),
    ("C4-w025", "C2", "Weighted 0.25 vs organic-only (C4w025-C2)"),
    ("C4-w050", "C2", "Weighted 0.50 vs organic-only (C4w050-C2)"),
]


def load_ranked(name):
    users = np.load(OUT / f"{name}_ranked_users.npy")
    items = np.load(OUT / f"{name}_ranked_items.npy")
    return {int(u): items[i] for i, u in enumerate(users)}


def filter_test(test, eligible, flag):
    sub = test.filter(pl.col("uid").is_in(list(eligible)))
    if flag is not None:
        sub = sub.filter(pl.col("is_organic") == flag)
    return sub


def paired_bootstrap(a, b, n_resamples=1000, seed=42):
    common = sorted(set(a) & set(b))
    diffs = np.array([a[u] - b[u] for u in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.choice(len(diffs), size=len(diffs), replace=True)
        boot[i] = diffs[idx].mean()
    return {
        "n_users": len(common),
        "point":   float(diffs.mean()),
        "ci_lo":   float(np.percentile(boot, 2.5)),
        "ci_hi":   float(np.percentile(boot, 97.5)),
    }


def main():
    eligible = set(np.load(CONDITIONS / "eligible_test_users.npy").tolist())
    test = pl.read_parquet(PROCESSED / "final_test.parquet")

    rows = []
    for cond_a, cond_b, label in COMPARISONS:
        ranked_a = load_ranked(cond_a)
        ranked_b = load_ranked(cond_b)
        for set_name, flag in TARGET_SETS.items():
            sub = filter_test(test, eligible, flag)
            # per_user_ndcg returns dict uid -> ndcg@k
            a = per_user_ndcg(ranked_a, sub, k=10)
            b = per_user_ndcg(ranked_b, sub, k=10)
            bs = paired_bootstrap(a, b)
            rows.append({
                "comparison": label,
                "a": cond_a, "b": cond_b,
                "target_set": set_name,
                **bs,
            })
            print(f"{label:55s} {set_name:6s} "
                  f"diff={bs['point']:+.4f} "
                  f"CI=[{bs['ci_lo']:+.4f},{bs['ci_hi']:+.4f}] "
                  f"n={bs['n_users']}", flush=True)

    pl.DataFrame(rows).write_csv(OUT / "rq2_bootstrap.csv")
    print(f"\nSaved {OUT / 'rq2_bootstrap.csv'}")


if __name__ == "__main__":
    main()