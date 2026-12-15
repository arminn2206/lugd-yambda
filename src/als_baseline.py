"""iALS (implicit ALS, CPU) in training condition C1, evaluated on T-all / T-org / T-rec.

Follows benchmarks/models/bpr_als/main.py:
- binary user-item matrix of unique (uid, item_id) pairs from training Listen+ events
- implicit's AlternatingLeastSquares, factors=64, score = user_vector . item_vector
- top-100 over all training items (already-heard items are NOT removed, as in the official code)
Deviation (compute budget): the official script uses the GPU version with Optuna search over
iterations in [10, 300] and regularization in [1e-5, 1]. We run the CPU version with a small grid,
tuned on the validation day by NDCG@100 on T-all, and use the same model for all three target sets.
"""
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import polars as pl
import scipy.sparse as sp
from implicit.cpu.als import AlternatingLeastSquares

from config import KS, NUM_RANKED, PROCESSED, RESULTS
from metrics import evaluate

GRID = [{"iterations": it, "regularization": reg} for it in (10, 30) for reg in (0.01, 0.1, 1.0)]
TARGET_SETS = {"T-all": None, "T-org": 1, "T-rec": 0}


def matrix(train: pl.DataFrame):
    pairs = train.select("uid", "item_id").unique()
    uids = np.sort(pairs["uid"].unique().to_numpy())
    items = np.sort(pairs["item_id"].unique().to_numpy())
    rows = np.searchsorted(uids, pairs["uid"].to_numpy())
    cols = np.searchsorted(items, pairs["item_id"].to_numpy())
    m = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(uids), len(items)))
    return m, uids, items


def fit(m, iterations, regularization, seed=42):
    als = AlternatingLeastSquares(factors=64, regularization=regularization, iterations=iterations,
                                  random_state=seed, calculate_training_loss=False)
    als.fit(m, show_progress=False)
    return als.user_factors, als.item_factors


def rank(user_f, item_f, uids, items, batch=256) -> dict[int, np.ndarray]:
    out = {}
    for s in range(0, len(uids), batch):
        scores = user_f[s:s + batch] @ item_f.T
        top = np.argpartition(-scores, NUM_RANKED, axis=1)[:, :NUM_RANKED]
        order = np.take_along_axis(scores, top, 1).argsort(axis=1)[:, ::-1]
        top = np.take_along_axis(top, order, 1)
        for i, u in enumerate(uids[s:s + batch]):
            out[int(u)] = items[top[i]]
    return out


def sub(df, flag):
    return df if flag is None else df.filter(pl.col("is_organic") == flag)


def tune() -> list[dict]:
    tune_train = pl.read_parquet(PROCESSED / "tune_train.parquet")
    val = pl.read_parquet(PROCESSED / "tune_val.parquet")
    m, uids, items = matrix(tune_train)
    del tune_train
    print(f"tune matrix {m.shape}, nnz {m.nnz:,}", flush=True)
    tuning = []
    for hp in GRID:
        t0 = time.time()
        uf, itf = fit(m, **hp)
        res = evaluate(rank(uf, itf, uids, items), val, len(items), KS)
        tuning.append({**hp, "val_NDCG@100": res["NDCG@100"], "seconds": round(time.time() - t0)})
        print(tuning[-1], flush=True)
    return tuning


def main() -> None:
    # Run the grid once (python als_baseline.py tune); the final run reads the saved grid.
    out = RESULTS / "baselines"
    grid_file = out / "ials_tuning.json"
    if len(sys.argv) > 1 and sys.argv[1] == "tune" or not grid_file.exists():
        tuning = tune()
        grid_file.write_text(json.dumps({"grid": tuning}, indent=2))
        return
    tuning = json.loads(grid_file.read_text())["grid"]
    best = max(tuning, key=lambda r: r["val_NDCG@100"])
    hp = {"iterations": best["iterations"], "regularization": best["regularization"]}

    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    m, uids, items = matrix(train)
    uf, itf = fit(m, **hp)
    ranked = rank(uf, itf, uids, items)
    rows = [{"target_set": t, "model": "iALS", **evaluate(ranked, sub(test, f), len(items), KS)}
            for t, f in TARGET_SETS.items()]

    pl.DataFrame(rows).write_csv(out / "ials_C1.csv")
    grid_file.write_text(json.dumps({"grid": tuning, "best": hp}, indent=2))
    np.save(out / "ials_C1_ranked_users.npy", np.array(list(ranked.keys())))
    np.save(out / "ials_C1_ranked_items.npy", np.stack(list(ranked.values())))
    with pl.Config(tbl_cols=10, float_precision=4, tbl_width_chars=200):
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    sys.exit(main())
