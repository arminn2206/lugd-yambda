"""NumPy/Polars port of the official Yambda metrics (benchmarks/yambda/evaluation/metrics.py).

Definitions, as in the current official code:
- targets of a user = list of item_ids in the evaluation period (repeated listens are kept,
  so a track played 3 times counts 3 times in the target length, exactly as in the official code)
- hit at position j = the j-th recommended item is any of the user's target items
- Recall@k  = hits in top k / min(len(targets), k), averaged over users with >= 1 target
- NDCG@k    = DCG@k / IDCG@k per user, averaged; IDCG uses min(len(targets), k) ideal hits
- Coverage@k = distinct items in all users' top-k lists / number of items in the training set

The official code had two bugs that were fixed after the paper was published (see comments
in their metrics.py). legacy=True reproduces the paper's version:
- Recall divided by len(targets) instead of min(len(targets), k)
- NDCG computed as sum(DCG) / sum(IDCG) over users instead of the mean of per-user ratios
"""
import numpy as np
import polars as pl


def hit_matrix(ranked: dict[int, np.ndarray], targets: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (user_ids, hits[U, N] as 0/1, target_lengths[U]) for users that have targets.

    ranked: uid -> array of N recommended item_ids (best first)
    targets: DataFrame with columns uid, item_id (one row per target event)
    """
    lengths = targets.group_by("uid").len().sort("uid")
    users = lengths["uid"].to_numpy()
    missing = [u for u in users if u not in ranked]
    assert not missing, f"{len(missing)} target users have no ranked list"

    n = len(next(iter(ranked.values())))
    rec = pl.DataFrame({
        "uid": np.repeat(users, n),
        "pos": np.tile(np.arange(n), len(users)),
        "item_id": np.concatenate([ranked[u] for u in users]),
    })
    target_pairs = targets.select("uid", "item_id").unique()
    hits_df = rec.join(target_pairs, on=["uid", "item_id"], how="semi")

    row = {u: i for i, u in enumerate(users)}
    hits = np.zeros((len(users), n), dtype=np.float64)
    hits[[row[u] for u in hits_df["uid"].to_list()], hits_df["pos"].to_numpy()] = 1.0
    return users, hits, lengths["len"].to_numpy()


def accuracy_metrics(hits: np.ndarray, lengths: np.ndarray, ks=(10, 100), legacy: bool = False) -> dict[str, float]:
    n = hits.shape[1]
    discounts = 1.0 / np.log2(np.arange(2, n + 2))
    ideal = (np.arange(n)[None, :] < lengths[:, None]).astype(np.float64)
    out = {}
    for k in ks:
        h = hits[:, :k].sum(axis=1)
        denom = lengths if legacy else np.minimum(lengths, k)
        out[f"Recall@{k}"] = float(np.mean(h / denom))

        dcg = (hits[:, :k] * discounts[:k]).sum(axis=1)
        idcg = (ideal[:, :k] * discounts[:k]).sum(axis=1)
        if legacy:
            out[f"NDCG@{k}"] = float(dcg.sum() / idcg.sum())
        else:
            out[f"NDCG@{k}"] = float(np.mean(np.where(idcg == 0, 0.0, dcg / np.where(idcg == 0, 1, idcg))))
    return out


def coverage(ranked: dict[int, np.ndarray], num_train_items: int, ks=(10, 100)) -> dict[str, float]:
    lists = np.stack(list(ranked.values()))
    return {f"Coverage@{k}": len(np.unique(lists[:, :k])) / num_train_items for k in ks}


def evaluate(ranked, targets, num_train_items, ks=(10, 100), legacy=False) -> dict[str, float]:
    _, hits, lengths = hit_matrix(ranked, targets)
    res = accuracy_metrics(hits, lengths, ks, legacy)
    res.update(coverage(ranked, num_train_items, ks))
    res["users"] = int(len(lengths))
    return res


if __name__ == "__main__":
    # Tiny hand-checked example.
    # user 1: targets {a=1, b=2}; list [1, 9, 2] -> hits at pos 0 and 2
    # user 2: targets {3} listened twice -> length 2; list [9, 3, 8] -> hit at pos 1
    ranked = {1: np.array([1, 9, 2]), 2: np.array([9, 3, 8])}
    targets = pl.DataFrame({"uid": [1, 1, 2, 2], "item_id": [1, 2, 3, 3]})
    _, hits, lengths = hit_matrix(ranked, targets)
    assert hits.tolist() == [[1, 0, 1], [0, 1, 0]] and lengths.tolist() == [2, 2]
    m = accuracy_metrics(hits, lengths, ks=(1, 3))
    # Recall@1: user1 1/min(2,1)=1, user2 0/1=0 -> 0.5
    assert abs(m["Recall@1"] - 0.5) < 1e-12
    # Recall@3: user1 2/2=1, user2 1/2=0.5 -> 0.75
    assert abs(m["Recall@3"] - 0.75) < 1e-12
    # NDCG@3 user1: (1 + 1/log2(4)) / (1 + 1/log2(3)); user2: (1/log2(3)) / (1 + 1/log2(3))
    d = 1 / np.log2([2, 3, 4])
    u1 = (d[0] + d[2]) / (d[0] + d[1])
    u2 = d[1] / (d[0] + d[1])
    assert abs(m["NDCG@3"] - (u1 + u2) / 2) < 1e-12
    print("metrics self-check passed")
