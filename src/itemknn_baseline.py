"""ItemKNN (item-based cosine, implicit) in training condition C1.

Evaluated on T-all / T-org / T-rec, same convention as als_baseline.py.

This is the item-based variant: cosine similarity over item columns of the
time-decayed user-item matrix. It is not the official user-based implementation
in benchmarks/models/itemknn/main.py, which is GPU/torch-based and too heavy
for a CPU-only run. For RQ1 it gives a second personalised model.

Hyperparameter: `hours`, the decay half-life proxy used by the official ItemKNN.
Tuned on the validation day by NDCG@100 on T-all.
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import gc, json, sys, time
import numpy as np
import polars as pl
import torch

from config import KS, NUM_RANKED, PROCESSED, RESULTS
from metrics import evaluate

HOURS = [0, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032,
         0.064, 0.128, 0.256, 0.5, 1.0, 2.0]
DECAY = 0.9
TARGET_SETS = {"T-all": None, "T-org": 1, "T-rec": 0}
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def mappings(train):
    return (np.sort(train["uid"].unique().to_numpy()),
            np.sort(train["item_id"].unique().to_numpy()))


def sparse_binary(train, uids, items):
    p = train.select("uid", "item_id").unique()
    r = np.searchsorted(uids, p["uid"].to_numpy())
    c = np.searchsorted(items, p["item_id"].to_numpy())
    idx = torch.tensor(np.stack([r, c]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.ones(len(r)), (len(uids), len(items))).coalesce()


def sparse_weighted(train, uids, items, tau):
    if tau == 0.0:
        d = train.sort("timestamp").group_by("uid").tail(1).select("uid", "item_id")
        w = np.ones(len(d), dtype=np.float32)
    else:
        d = (train
             .with_columns(pl.col("timestamp").max().over("uid").alias("mt"))
             .with_columns((pl.col("mt") - pl.col("timestamp")).alias("d"))
             .with_columns((tau ** pl.col("d")).cast(pl.Float32).alias("w"))
             .group_by("uid", "item_id").agg(pl.col("w").sum().alias("w")))
        w = d["w"].to_numpy().astype(np.float32)
    r = np.searchsorted(uids, d["uid"].to_numpy())
    c = np.searchsorted(items, d["item_id"].to_numpy())
    m = w > 1e-9
    idx = torch.tensor(np.stack([r[m], c[m]]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(w[m]), (len(uids), len(items))).coalesce()


def normalize_columns(t):
    t = t.coalesce()
    idx, val = t.indices(), t.values()
    cols = idx[1]
    uniq, inv = torch.unique(cols, return_inverse=True)
    ss = torch.zeros(len(uniq), dtype=val.dtype, device=val.device)
    ss.scatter_add_(0, inv, val ** 2)
    n = (ss + 1e-12).sqrt()
    return torch.sparse_coo_tensor(idx, val / n[inv], t.shape)


def tau_from_hour(h):
    return 0.0 if h == 0 else DECAY ** (1.0 / (3600.0 * h))


def rank_all(user_embs, item_embs, items, batch=128):
    """user_embs: (U, U) dense, item_embs: (U, I) sparse normalized."""
    n = user_embs.shape[0]
    out = {}
    item_embs_t = item_embs.t()  # (I, U)
    for s in range(0, n, batch):
        ue = user_embs[s:s + batch].to(DEVICE)                  # (b, U)
        # scores = ue @ item_embs_t.T  -> (b, I)
        scores = torch.sparse.mm(item_embs_t, ue.t()).t().to_dense()
        top = scores.topk(NUM_RANKED, dim=1).indices
        for i in range(ue.shape[0]):
            out[s + i] = items[top[i].cpu().numpy()]
    return out


def fit(train, hour):
    uids, items = mappings(train)
    ref = sparse_binary(train, uids, items).to(DEVICE)
    qry = sparse_weighted(train, uids, items, tau_from_hour(hour)).to(DEVICE)
    uu = torch.sparse.mm(qry, ref.t()).to_dense()
    uu = torch.nn.functional.normalize(uu, dim=-1)
    item_embs = normalize_columns(ref.t()).to(DEVICE)
    return uids, items, uu, item_embs


def evaluate_set(ranked, test, flag, n_items):
    sub = test if flag is None else test.filter(pl.col("is_organic") == flag)
    return evaluate(ranked, sub, n_items, KS)


def sub_frame(df, flag):
    return df if flag is None else df.filter(pl.col("is_organic") == flag)