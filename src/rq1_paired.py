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
    if (OUT / "itemknn_C1_ranked_users.npy").exists():
        ru, ri = np.load(OUT / "itemknn_C1_ranked_users.npy"), np.load(OUT / "itemknn_C1_ranked_items.npy")
        models["ItemKNN"] = dict(zip(ru.tolist(), ri))
    if (OUT / "bpr_C1_ranked_users.npy").exists():
        ru, ri = np.load(OUT / "bpr_C1_ranked_users.npy"), np.load(OUT / "bpr_C1_ranked_items.npy")
        models["BPR"] = dict(zip(ru.tolist(), ri))

    common_users = set.intersection(*[set(m.keys()) for m in models.values()])

    test = test.filter(pl.col("uid").is_in(list(common_users)))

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

def itemknn_gap() -> None:
    """Paired bootstrap of ItemKNN minus iALS on each target set (all users of that target set).

    This is the leaderboard-flip test. On T-org we expect ItemKNN to be well ahead of iALS;
    on T-rec we expect iALS to be well ahead of ItemKNN. Both effects should have CIs that
    exclude zero.
    """
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    ru_i, ri_i = np.load(OUT / "ials_C1_ranked_users.npy"), np.load(OUT / "ials_C1_ranked_items.npy")
    ials = dict(zip(ru_i.tolist(), ri_i))
    ru_k, ri_k = np.load(OUT / "itemknn_C1_ranked_users.npy"), np.load(OUT / "itemknn_C1_ranked_items.npy")
    itemknn = dict(zip(ru_k.tolist(), ri_k))
    common_keys = set(ials.keys()) & set(itemknn.keys())

    rng = np.random.default_rng(2)
    rows = []
    for tname, flag in [("T-all", None), ("T-org", 1), ("T-rec", 0)]:
        tgt = test if flag is None else test.filter(pl.col("is_organic") == flag)
        tgt = tgt.filter(pl.col("uid").is_in(list(common_keys)))
        for k in KS:
            a, b = per_user_ndcg(itemknn, tgt, k), per_user_ndcg(ials, tgt, k)
            common = sorted(set(a) & set(b))
            diff = np.array([a[u] - b[u] for u in common])
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            rows.append({
                "target_set": tname, "metric": f"NDCG@{k}", "users": len(diff),
                "ItemKNN": float(np.mean([a[u] for u in common])),
                "iALS": float(np.mean([b[u] for u in common])),
                "ItemKNN_minus_iALS": float(diff.mean()),
                "relative_gain": float(diff.mean() / np.mean([b[u] for u in common])),
                "ci95_low": float(np.percentile(boots, 2.5)),
                "ci95_high": float(np.percentile(boots, 97.5)),
            })
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "rq1_itemknn_vs_ials.csv")
    with pl.Config(tbl_cols=12, float_precision=4, tbl_width_chars=220):
        print(df)

def bpr_gap() -> None:
    """Paired bootstrap of BPR minus iALS on each target set (all users of that target set).

    Tests where BPR lands relative to iALS. If BPR flips like ItemKNN (wins organic,
    loses rec), the flip story is model-class-general. If BPR flips the other way or
    ties, the flip is specific to co-occurrence models.
    """
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    ru_i, ri_i = np.load(OUT / "ials_C1_ranked_users.npy"), np.load(OUT / "ials_C1_ranked_items.npy")
    ials = dict(zip(ru_i.tolist(), ri_i))
    ru_b, ri_b = np.load(OUT / "bpr_C1_ranked_users.npy"), np.load(OUT / "bpr_C1_ranked_items.npy")
    bpr = dict(zip(ru_b.tolist(), ri_b))
    common_keys = set(ials.keys()) & set(bpr.keys())

    rng = np.random.default_rng(3)
    rows = []
    for tname, flag in [("T-all", None), ("T-org", 1), ("T-rec", 0)]:
        tgt = test if flag is None else test.filter(pl.col("is_organic") == flag)
        tgt = tgt.filter(pl.col("uid").is_in(list(common_keys)))
        for k in KS:
            a, b = per_user_ndcg(bpr, tgt, k), per_user_ndcg(ials, tgt, k)
            common = sorted(set(a) & set(b))
            diff = np.array([a[u] - b[u] for u in common])
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            rows.append({
                "target_set": tname, "metric": f"NDCG@{k}", "users": len(diff),
                "BPR": float(np.mean([a[u] for u in common])),
                "iALS": float(np.mean([b[u] for u in common])),
                "BPR_minus_iALS": float(diff.mean()),
                "relative_gain": float(diff.mean() / np.mean([b[u] for u in common])),
                "ci95_low": float(np.percentile(boots, 2.5)),
                "ci95_high": float(np.percentile(boots, 97.5)),
            })
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "rq1_bpr_vs_ials.csv")
    with pl.Config(tbl_cols=12, float_precision=4, tbl_width_chars=220):
        print(df)

def bpr_vs_itemknn() -> None:
    """Paired bootstrap of BPR minus ItemKNN on each target set."""
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    ru_k, ri_k = np.load(OUT / "itemknn_C1_ranked_users.npy"), np.load(OUT / "itemknn_C1_ranked_items.npy")
    itemknn = dict(zip(ru_k.tolist(), ri_k))
    ru_b, ri_b = np.load(OUT / "bpr_C1_ranked_users.npy"), np.load(OUT / "bpr_C1_ranked_items.npy")
    bpr = dict(zip(ru_b.tolist(), ri_b))
    common_keys = set(itemknn.keys()) & set(bpr.keys())

    rng = np.random.default_rng(4)
    rows = []
    for tname, flag in [("T-all", None), ("T-org", 1), ("T-rec", 0)]:
        tgt = test if flag is None else test.filter(pl.col("is_organic") == flag)
        tgt = tgt.filter(pl.col("uid").is_in(list(common_keys)))
        for k in KS:
            a, b = per_user_ndcg(bpr, tgt, k), per_user_ndcg(itemknn, tgt, k)
            common = sorted(set(a) & set(b))
            diff = np.array([a[u] - b[u] for u in common])
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            rows.append({
                "target_set": tname, "metric": f"NDCG@{k}", "users": len(diff),
                "BPR": float(np.mean([a[u] for u in common])),
                "ItemKNN": float(np.mean([b[u] for u in common])),
                "BPR_minus_ItemKNN": float(diff.mean()),
                "relative_gain": float(diff.mean() / np.mean([b[u] for u in common])),
                "ci95_low": float(np.percentile(boots, 2.5)),
                "ci95_high": float(np.percentile(boots, 97.5)),
            })
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "rq1_bpr_vs_itemknn.csv")
    with pl.Config(tbl_cols=12, float_precision=4, tbl_width_chars=220):
        print(df)

def bpr_vs_decaypop() -> None:
    """Paired bootstrap of BPR minus DecayPop on each target set (all users of that target set).

    DecayPop is not saved as an .npy (it is a single popularity list per user); we
    reconstruct it exactly as model_gap() does. The tuning file has the DecayPop
    half-life per target set (all three chose 2 hours in the earlier run).
    """
    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    tuning = json.loads((OUT / "decaypop_tuning.json").read_text())
    users = train["uid"].unique().to_numpy()
    ru, ri = np.load(OUT / "bpr_C1_ranked_users.npy"), np.load(OUT / "bpr_C1_ranked_items.npy")
    bpr = dict(zip(ru.tolist(), ri))

    rng = np.random.default_rng(5)
    rows = []
    for tname, flag in [("T-all", None), ("T-org", 1), ("T-rec", 0)]:
        tgt = test if flag is None else test.filter(pl.col("is_organic") == flag)
        decay = dict.fromkeys(map(int, users), popularity_list(train, tuning[tname]["best_hours"]))
        for k in KS:
            a, b = per_user_ndcg(bpr, tgt, k), per_user_ndcg(decay, tgt, k)
            common = sorted(set(a) & set(b))
            diff = np.array([a[u] - b[u] for u in common])
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            rows.append({
                "target_set": tname, "metric": f"NDCG@{k}", "users": len(diff),
                "BPR": float(np.mean([a[u] for u in common])),
                "DecayPop": float(np.mean([b[u] for u in common])),
                "BPR_minus_DecayPop": float(diff.mean()),
                "relative_gain": float(diff.mean() / np.mean([b[u] for u in common])),
                "ci95_low": float(np.percentile(boots, 2.5)),
                "ci95_high": float(np.percentile(boots, 97.5)),
            })
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "rq1_bpr_vs_decaypop.csv")
    with pl.Config(tbl_cols=12, float_precision=4, tbl_width_chars=220):
        print(df)

if __name__ == "__main__":
    main()
    model_gap()
    itemknn_gap()
    bpr_gap()
    bpr_vs_itemknn()
    bpr_vs_decaypop()
