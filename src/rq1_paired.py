"""RQ1 robustness check: organic vs recommendation-driven targets for the SAME users.

T-org and T-rec are evaluated on different user groups (3,238 vs 2,858 users), so a raw gap
could come from the users rather than from the target type. Here we keep only the 1,497 test users
who have both kinds of targets and compute, per user, NDCG@k on T-org minus NDCG@k on T-rec.
A paired bootstrap over users (1,000 resamples) gives a 95% confidence interval for the mean difference.
"""
import json

import numpy as np
import polars as pl

from config import KS, PROCESSED, RESULTS
from metrics import hit_matrix
from popularity_baselines import popularity_list

OUT = RESULTS / "baselines"


def per_user_ndcg(ranked, targets, k):
    users, hits, lengths = hit_matrix(ranked, targets)
    d = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits[:, :k] * d).sum(1)
    idcg = np.array([d[: min(L, k)].sum() for L in lengths])
    return dict(zip(users.tolist(), dcg / idcg))


def main() -> None:
    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    both = test.group_by("uid").agg(pl.col("is_organic").n_unique()).filter(pl.col("is_organic") == 2)["uid"]
    test = test.filter(pl.col("uid").is_in(both.implode()))
    users = train["uid"].unique().to_numpy()
    tuning = json.loads((OUT / "decaypop_tuning.json").read_text())

    models = {
        "MostPop": dict.fromkeys(map(int, users), popularity_list(train, None)),
        "DecayPop": dict.fromkeys(map(int, users), popularity_list(train, tuning["T-all"]["best_hours"])),
    }
    if (OUT / "ials_C1_ranked_users.npy").exists():
        ru, ri = np.load(OUT / "ials_C1_ranked_users.npy"), np.load(OUT / "ials_C1_ranked_items.npy")
        models["iALS"] = dict(zip(ru.tolist(), ri))

    rng = np.random.default_rng(0)
    rows = []
    for name, ranked in models.items():
        for k in KS:
            org = per_user_ndcg(ranked, test.filter(pl.col("is_organic") == 1), k)
            rec = per_user_ndcg(ranked, test.filter(pl.col("is_organic") == 0), k)
            ids = sorted(org)
            diff = np.array([org[u] - rec[u] for u in ids])
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            rows.append({"model": name, "metric": f"NDCG@{k}", "users": len(ids),
                         "T-org": float(np.mean([org[u] for u in ids])),
                         "T-rec": float(np.mean([rec[u] for u in ids])),
                         "diff_org_minus_rec": float(diff.mean()),
                         "ci95_low": float(np.percentile(boots, 2.5)),
                         "ci95_high": float(np.percentile(boots, 97.5))})
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "rq1_paired_same_users.csv")
    with pl.Config(tbl_cols=10, float_precision=4, tbl_width_chars=200):
        print(df)


def model_gap() -> None:
    """Paired bootstrap of iALS minus DecayPop on each target set (all users of that target set)."""
    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    tuning = json.loads((OUT / "decaypop_tuning.json").read_text())
    users = train["uid"].unique().to_numpy()
    ru, ri = np.load(OUT / "ials_C1_ranked_users.npy"), np.load(OUT / "ials_C1_ranked_items.npy")
    ials = dict(zip(ru.tolist(), ri))
    rng = np.random.default_rng(1)
    rows = []
    for tname, flag in [("T-all", None), ("T-org", 1), ("T-rec", 0)]:
        tgt = test if flag is None else test.filter(pl.col("is_organic") == flag)
        decay = dict.fromkeys(map(int, users), popularity_list(train, tuning[tname]["best_hours"]))
        for k in KS:
            a, b = per_user_ndcg(ials, tgt, k), per_user_ndcg(decay, tgt, k)
            diff = np.array([a[u] - b[u] for u in sorted(a)])
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            rows.append({"target_set": tname, "metric": f"NDCG@{k}", "users": len(diff),
                         "iALS": float(np.mean(list(a.values()))), "DecayPop": float(np.mean(list(b.values()))),
                         "iALS_minus_DecayPop": float(diff.mean()), "relative_gain": float(diff.mean() / np.mean(list(b.values()))),
                         "ci95_low": float(np.percentile(boots, 2.5)), "ci95_high": float(np.percentile(boots, 97.5))})
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "rq1_ials_vs_decaypop.csv")
    with pl.Config(tbl_cols=12, float_precision=4, tbl_width_chars=220):
        print(df)


if __name__ == "__main__":
    main()
    model_gap()
