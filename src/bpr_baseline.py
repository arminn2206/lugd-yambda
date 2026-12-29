"""BPR (implicit, CPU) in training condition C1.

Evaluated on T-all / T-org / T-rec, same convention as als_baseline.py.

Binary user-item matrix of unique (uid, item_id) pairs from training Listen+
events. BayesianPersonalizedRanking with factors=64. The official script uses
the GPU version and Optuna; here we use a small CPU grid on the validation day.
"""
import gc
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import polars as pl
import scipy.sparse as sp

try:
    from implicit.cpu.bpr import BayesianPersonalizedRanking
except ImportError:
    from implicit.bpr import BayesianPersonalizedRanking

from config import KS, NUM_RANKED, PROCESSED, RESULTS
from metrics import evaluate

# Small CPU grid. The official search is wider (iterations 10-300,
# learning_rate 1e-5-0.1, regularization 1e-5-1).
GRID = [
    {"iterations": it, "learning_rate": lr, "regularization": reg}
    for it in (20, 50)
    for lr in (0.01, 0.05)
    for reg in (0.01, 0.1)
]

TARGET_SETS = {"T-all": None, "T-org": 1, "T-rec": 0}


def matrix(train: pl.DataFrame):
    pairs = train.select("uid", "item_id").unique()

    uids = np.sort(pairs["uid"].unique().to_numpy())
    items = np.sort(pairs["item_id"].unique().to_numpy())

    rows = np.searchsorted(uids, pairs["uid"].to_numpy())
    cols = np.searchsorted(items, pairs["item_id"].to_numpy())

    m = sp.csr_matrix(
        (np.ones(len(rows), np.float32), (rows, cols)),
        shape=(len(uids), len(items)),
    )
    return m, uids, items


def fit(m, hp, seed=42):
    model = BayesianPersonalizedRanking(
        factors=64,
        learning_rate=hp["learning_rate"],
        regularization=hp["regularization"],
        iterations=hp["iterations"],
        random_state=seed,
        verify_negative_samples=True,
    )
    try:
        model.fit(m, show_progress=False)
    except TypeError:
        model.fit(m)
    return np.asarray(model.user_factors), np.asarray(model.item_factors)


def rank(model, m, uids, items):
    """Top-100 per user, padded with a sentinel that cannot match any target.

    items is uint32, so -1 overflows; use max+1 (still far below uint32 max).
    """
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
            pad = np.full(NUM_RANKED - len(arr), sentinel, dtype=arr.dtype)
            arr = np.concatenate([arr, pad])
        out[int(u)] = arr
    if n_short:
        print(f"  padded {n_short}/{len(uids)} users", flush=True)
    return out


def sub(df, flag):
    return df if flag is None else df.filter(pl.col("is_organic") == flag)


def tune():
    tune_train = pl.read_parquet(PROCESSED / "tune_train.parquet")
    val = pl.read_parquet(PROCESSED / "tune_val.parquet")

    m, uids, items = matrix(tune_train)

    tuning = []
    for hp in GRID:
        t0 = time.time()
        uf, itf = fit(m, hp)
        ranked = rank(uf, itf, uids, items)
        res = evaluate(ranked, val, len(items), KS)
        tuning.append({
            **hp,
            "val_NDCG@100": res["NDCG@100"],
            "seconds": round(time.time() - t0),
        })
        print(tuning[-1], flush=True)
        del uf, itf, ranked
        gc.collect()
    return tuning


def main():
    out = RESULTS / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    grid_file = out / "bpr_tuning.json"

    if (len(sys.argv) > 1 and sys.argv[1] == "tune") or not grid_file.exists():
        tuning = tune()
        grid_file.write_text(json.dumps({"grid": tuning}, indent=2))

    tuning = json.loads(grid_file.read_text())["grid"]
    best = max(tuning, key=lambda r: r["val_NDCG@100"])
    hp = {k: best[k] for k in ("iterations", "learning_rate", "regularization")}

    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    test = pl.read_parquet(PROCESSED / "final_test.parquet")

    m, uids, items = matrix(train)
    uf, itf = fit(m, hp)
    ranked = rank(uf, itf, uids, items)

    rows = [
        {
            "target_set": t,
            "model": "BPR",
            **evaluate(ranked, sub(test, f), len(items), KS),
        }
        for t, f in TARGET_SETS.items()
    ]

    pl.DataFrame(rows).write_csv(out / "bpr_C1.csv")
    np.save(out / "bpr_C1_ranked_users.npy",
            np.array(list(ranked.keys())))
    np.save(out / "bpr_C1_ranked_items.npy",
            np.stack(list(ranked.values())))

    with pl.Config(tbl_cols=10, float_precision=4, tbl_width_chars=200):
        print(pl.DataFrame(rows))
    print("best hp:", hp)


if __name__ == "__main__":
    main()