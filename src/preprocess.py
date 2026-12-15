"""Preprocessing: Listen+ filter, official global temporal split, three target sets.

Follows benchmarks/yambda/processing/timesplit.py (flat_split_train_val_test):
- train:      timestamp <  cut                         (cut depends on whether a validation day is used)
- validation: [TEST_TS - VAL - GAP, TEST_TS - GAP)      (only users seen in train)
- test:       timestamp >= TEST_TS                       (only users seen in train)
Test/validation items are NOT restricted to training items (official default).

Two configurations are written, exactly like the official scripts:
- "tune":  train before the validation day; validation day used to pick hyperparameters
- "final": train on everything before the gap; test day used for reporting

Each evaluation file keeps the is_organic flag, so the target sets are:
T-all = all rows, T-org = is_organic == 1, T-rec = is_organic == 0.
"""
import polars as pl

from config import GAP_SIZE, LISTEN_THRESHOLD, PROCESSED, RAW, TEST_TIMESTAMP, VAL_SIZE

COLS = ["uid", "item_id", "timestamp", "is_organic"]


def listen_plus() -> pl.LazyFrame:
    return (
        pl.scan_parquet(RAW / "listens.parquet")
        .filter(pl.col("played_ratio_pct") >= LISTEN_THRESHOLD)
        .select(COLS)
    )


def split(df: pl.LazyFrame, with_val: bool):
    if with_val:
        train_cut = TEST_TIMESTAMP - GAP_SIZE - VAL_SIZE - GAP_SIZE
    else:
        train_cut = TEST_TIMESTAMP - GAP_SIZE
    train = df.filter(pl.col("timestamp") < train_cut).collect()
    train_users = train.select("uid").unique()

    if with_val:
        lo, hi = TEST_TIMESTAMP - VAL_SIZE - GAP_SIZE, TEST_TIMESTAMP - GAP_SIZE
        evaluation = df.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi))
    else:
        evaluation = df.filter(pl.col("timestamp") >= TEST_TIMESTAMP)
    evaluation = evaluation.collect().join(train_users, on="uid", how="semi")
    return train, evaluation


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = listen_plus()
    for name, with_val, eval_name in [("tune", True, "val"), ("final", False, "test")]:
        train, evaluation = split(df, with_val)
        train.write_parquet(PROCESSED / f"{name}_train.parquet")
        evaluation.write_parquet(PROCESSED / f"{name}_{eval_name}.parquet")
        print(
            f"[{name}] train: {train.height:,} events, {train['uid'].n_unique():,} users, "
            f"{train['item_id'].n_unique():,} items | {eval_name}: {evaluation.height:,} events, "
            f"{evaluation['uid'].n_unique():,} users, organic share {evaluation['is_organic'].mean():.2%}"
        )


if __name__ == "__main__":
    main()
