"""Random, MostPop and DecayPop on the three target sets (training condition C1 = all Listen+).

Follows benchmarks/models/popularity/main.py and models/random_rec/main.py:
- MostPop: items ranked by number of training Listen+ events.
- DecayPop: each training event weighted by tau^(t_max - t), tau = 0.9^(1 / (hours * 3600));
  the half-life parameter `hours` is chosen on the validation day by NDCG@100.
  We tune it separately for each target set (T-all, T-org, T-rec).
- Random: 100 uniformly random training items per user, averaged over 2 repeats.
All users seen in training get the same non-personalised list (as in the official code);
metrics are averaged over users who have at least one target in the given target set.
"""
import json

import numpy as np
import polars as pl

from config import DAY, KS, NUM_RANKED, PROCESSED, RESULTS
from metrics import evaluate

HOURS = [0.5, 1, 2, 3, 6, 12, 24]   # official search grid
TARGET_SETS = {"T-all": None, "T-org": 1, "T-rec": 0}


def targets_for(df: pl.DataFrame, organic: int | None) -> pl.DataFrame:
    return df if organic is None else df.filter(pl.col("is_organic") == organic)


def popularity_list(train: pl.DataFrame, hours: float | None) -> np.ndarray:
    if hours is None:   # MostPop
        scores = train.group_by("item_id").len().rename({"len": "score"})
    else:               # DecayPop
        tau = 0.9 ** (1 / DAY / (hours / 24))
        t_max = train["timestamp"].max()
        scores = (
            train.select("item_id", (tau ** (t_max - pl.col("timestamp"))).alias("w"))
            .group_by("item_id").agg(pl.col("w").sum().alias("score"))
        )
    return scores.sort(["score", "item_id"], descending=[True, False]).head(NUM_RANKED)["item_id"].to_numpy()


def same_list_for_all(users: np.ndarray, items: np.ndarray) -> dict[int, np.ndarray]:
    return {int(u): items for u in users}


def main() -> None:
    tune_train = pl.read_parquet(PROCESSED / "tune_train.parquet")
    val = pl.read_parquet(PROCESSED / "tune_val.parquet")
    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    test = pl.read_parquet(PROCESSED / "final_test.parquet")

    users = train["uid"].unique().sort().to_numpy()
    items = train["item_id"].unique().sort().to_numpy()
    n_items = len(items)
    tune_users = tune_train["uid"].unique().to_numpy()
    tune_n_items = tune_train["item_id"].n_unique()

    rows, legacy_rows, tuning = [], [], {}
    mostpop = same_list_for_all(users, popularity_list(train, None))
    rng = np.random.default_rng(0)
    random_runs = [
        {int(u): items[rng.integers(0, n_items, NUM_RANKED)] for u in users} for _ in range(2)
    ]

    for tname, flag in TARGET_SETS.items():
        tgt = targets_for(test, flag)

        # DecayPop: choose half-life on the validation day for this target set
        val_tgt = targets_for(val, flag)
        scores = {}
        for h in HOURS:
            lst = same_list_for_all(tune_users, popularity_list(tune_train, h))
            scores[h] = evaluate(lst, val_tgt, tune_n_items, KS)["NDCG@100"]
        best = max(scores, key=scores.get)
        tuning[tname] = {"val_ndcg@100_by_hours": scores, "best_hours": best}
        decaypop = same_list_for_all(users, popularity_list(train, best))

        rand = [evaluate(r, tgt, n_items, KS) for r in random_runs]
        rand_mean = {k: float(np.mean([r[k] for r in rand])) for k in rand[0] if k != "users"}
        rand_mean["users"] = rand[0]["users"]
        for model, res in [("Random", rand_mean),
                           ("MostPop", evaluate(mostpop, tgt, n_items, KS)),
                           ("DecayPop", evaluate(decaypop, tgt, n_items, KS))]:
            rows.append({"target_set": tname, "model": model, **res})

        if tname == "T-all":   # paper-comparable (pre-bug-fix) metric versions
            for model, lst in [("MostPop", mostpop), ("DecayPop", decaypop)]:
                legacy_rows.append({"model": model, **evaluate(lst, tgt, n_items, KS, legacy=True)})

    out = RESULTS / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out / "popularity_C1.csv")
    pl.DataFrame(legacy_rows).write_csv(out / "popularity_C1_T-all_legacy_metrics.csv")
    (out / "decaypop_tuning.json").write_text(json.dumps(tuning, indent=2))
    with pl.Config(tbl_rows=20, tbl_cols=20, float_precision=4, tbl_width_chars=200):
        print(pl.DataFrame(rows))
        print("Legacy (paper) metric version, T-all:")
        print(pl.DataFrame(legacy_rows))
    print(json.dumps({k: v["best_hours"] for k, v in tuning.items()}))


if __name__ == "__main__":
    main()
