"""Task 2: dataset statistics, data-quality checks and figures for Yambda-50M.

Outputs:
- results/stats/event_stats.csv        events / users / tracks / organic share per event type
- results/stats/split_stats.csv        Listen+ train and test after the official split
- results/stats/quality_checks.json    nulls, duplicates, value ranges, cold-start share, etc.
- results/stats/user_organic_share_percentiles.csv
- results/stats/popularity_by_source.csv
- results/figures/*.png                six figures for the report and slides
"""
import json

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from config import DAY, EVENT_TYPES, FIGURES, LISTEN_THRESHOLD, PROCESSED, RAW, RESULTS, TEST_TIMESTAMP

STATS = RESULTS / "stats"
ORG, REC, ONE = "#257de0", "#f47230", "#257de0"   # validated categorical slots 1-2 (dataviz default palette)
TEXT, GRID = "#333333", "#e7e7e7"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.titlecolor": TEXT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)


def main() -> None:
    STATS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    listens = f"'{RAW / 'listens.parquet'}'"

    # 1. Events per type
    rows = []
    for e in EVENT_TYPES:
        r = con.execute(
            f"SELECT count(*), count(DISTINCT uid), count(DISTINCT item_id), avg(is_organic) "
            f"FROM '{RAW / (e + '.parquet')}'"
        ).fetchone()
        rows.append({"event_type": e, "events": r[0], "users": r[1], "tracks": r[2], "organic_share": r[3]})
    total_users = con.execute(
        " UNION ".join(f"SELECT uid FROM '{RAW / (e + '.parquet')}'" for e in EVENT_TYPES)
        .join(["SELECT count(*) FROM (", ")"])
    ).fetchone()[0]
    events = pl.DataFrame(rows)
    events.write_csv(STATS / "event_stats.csv")

    # 2. Data-quality checks on listens
    q = con.execute(f"""
        SELECT count(*) - count(uid) - 0, count(*) - count(item_id), count(*) - count(timestamp),
               count(*) - count(is_organic), count(*) - count(played_ratio_pct),
               min(played_ratio_pct), max(played_ratio_pct), avg(CASE WHEN played_ratio_pct > 100 THEN 1 ELSE 0 END),
               min(timestamp), max(timestamp), avg(CASE WHEN timestamp % 5 = 0 THEN 1 ELSE 0 END),
               min(track_length_seconds), max(track_length_seconds),
               avg(CASE WHEN played_ratio_pct >= {LISTEN_THRESHOLD} THEN 1 ELSE 0 END),
               sum(CASE WHEN played_ratio_pct = {LISTEN_THRESHOLD} THEN 1 ELSE 0 END)
        FROM {listens}""").fetchone()
    dup = con.execute(f"SELECT count(*) - (SELECT count(*) FROM (SELECT DISTINCT * FROM {listens})) FROM {listens}").fetchone()[0]
    test = pl.read_parquet(PROCESSED / "final_test.parquet")
    train = pl.read_parquet(PROCESSED / "final_train.parquet")
    cold = test.join(train.select("item_id").unique(), on="item_id", how="anti").height / test.height
    no_org_users = train.group_by("uid").agg(pl.col("is_organic").max()).filter(pl.col("is_organic") == 0)
    quality = {
        "listens_null_counts": {"uid": q[0], "item_id": q[1], "timestamp": q[2], "is_organic": q[3], "played_ratio_pct": q[4]},
        "played_ratio_pct_min": q[5], "played_ratio_pct_max": q[6], "share_played_ratio_over_100": q[7],
        "timestamp_min_s": q[8], "timestamp_max_s": q[9], "timestamp_span_days": (q[9] - q[8]) / DAY,
        "share_timestamps_multiple_of_5": q[10],
        "track_length_seconds_min": q[11], "track_length_seconds_max": q[12],
        "share_listens_that_are_listen_plus": q[13], "listen_plus_rows_at_exactly_50pct": q[14],
        "exact_duplicate_listen_rows": dup,
        "total_distinct_users_all_event_types": total_users,
        "test_events_on_tracks_unseen_in_train_share": cold,
        "test_users": test["uid"].n_unique(),
        "test_users_with_organic_target": test.filter(pl.col("is_organic") == 1)["uid"].n_unique(),
        "test_users_with_rec_target": test.filter(pl.col("is_organic") == 0)["uid"].n_unique(),
        "test_users_with_both": test.group_by("uid").agg(pl.col("is_organic").n_unique()).filter(pl.col("is_organic") == 2).height,
        "test_users_without_organic_training_event": test.join(no_org_users, on="uid", how="semi")["uid"].n_unique(),
        "train_organic_listen_plus_events": int(train["is_organic"].sum()),
    }
    (STATS / "quality_checks.json").write_text(json.dumps(quality, indent=2, default=float))

    pl.DataFrame([
        {"split": "train (before gap)", "listen_plus_events": train.height, "users": train["uid"].n_unique(),
         "tracks": train["item_id"].n_unique(), "organic_share": train["is_organic"].mean()},
        {"split": "test (last day)", "listen_plus_events": test.height, "users": test["uid"].n_unique(),
         "tracks": test["item_id"].n_unique(), "organic_share": test["is_organic"].mean()},
    ]).write_csv(STATS / "split_stats.csv")

    # Fig 1: Listen+ events per user
    per_user = train.group_by("uid").len()["len"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(per_user, bins=np.logspace(0, np.log10(per_user.max()), 50), color=ONE, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    ax.set(xlabel="Listen+ events per user (training, log scale)", ylabel="Users",
           title="Users differ strongly in activity")
    ax.axvline(np.median(per_user), color=TEXT, lw=1, ls="--")
    ax.text(np.median(per_user) / 1.15, ax.get_ylim()[1] * 0.92, f"median {np.median(per_user):,.1f}", color=TEXT, ha="right")
    save(fig, "fig1_events_per_user.png")

    # Fig 2: long tail of track popularity
    per_item = np.sort(train.group_by("item_id").len()["len"].to_numpy())[::-1]
    share_top1 = per_item[: max(1, len(per_item) // 100)].sum() / per_item.sum()
    share_top20 = per_item[: len(per_item) // 5].sum() / per_item.sum()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.loglog(np.arange(1, len(per_item) + 1), per_item, color=ONE, lw=2)
    ax.set(xlabel="Track rank by popularity (log)", ylabel="Listen+ events (log)",
           title="Long tail: few tracks get most listens")
    ax.text(0.97, 0.95, f"top 1% of tracks: {share_top1:.0%} of listens\ntop 20% of tracks: {share_top20:.0%} of listens",
            transform=ax.transAxes, ha="right", va="top", color=TEXT)
    save(fig, "fig2_track_popularity_long_tail.png")
    quality["train_share_of_listens_on_top1pct_tracks"] = share_top1
    quality["train_share_of_listens_on_top20pct_tracks"] = share_top20

    # Fig 3: played_ratio_pct distribution (all listens)
    pr = con.execute(f"SELECT least(played_ratio_pct, 120) AS p, count(*) AS n FROM {listens} GROUP BY p ORDER BY p").fetchall()
    pr = pl.DataFrame(pr, schema=["p", "n"], orient="row")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(pr["p"], pr["n"], width=1.0, color=ONE)
    ax.set_yscale("log")
    ax.axvline(LISTEN_THRESHOLD, color=TEXT, lw=1, ls="--")
    ax.text(LISTEN_THRESHOLD + 2, 3e7, "Listen+ threshold (50%)", color=TEXT, va="top")
    ax.set(xlabel="Share of track played (%, values above 120 shown at 120)", ylabel="Listens (log scale)",
           title="Most listens are either skipped early or played fully")
    save(fig, "fig3_played_ratio.png")

    # Fig 4: per-user organic share
    share = train.group_by("uid").agg(pl.col("is_organic").mean())["is_organic"].to_numpy() * 100
    pct = np.percentile(share, [10, 25, 50, 75, 90])
    pl.DataFrame({"percentile": [10, 25, 50, 75, 90], "organic_share_pct": pct}).write_csv(
        STATS / "user_organic_share_percentiles.csv")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(share, bins=40, color=ONE, edgecolor="white", linewidth=0.5)
    ax.set(xlabel="Organic share of a user's training Listen+ events (%)", ylabel="Users",
           title="Some users listen mostly organically, others mostly via recommendations")
    ax.title.set_fontsize(10)
    ax.text(0.5, 0.95, f"10th pct {pct[0]:.1f}%  ·  median {pct[2]:.1f}%  ·  90th pct {pct[4]:.1f}%",
            transform=ax.transAxes, ha="center", va="top", color=TEXT)
    save(fig, "fig4_user_organic_share.png")

    # Fig 5: daily Listen+ volume by source, with the split
    daily = con.execute(f"""
        SELECT floor(timestamp / {DAY})::INT AS day, is_organic, count(*) AS n FROM {listens}
        WHERE played_ratio_pct >= {LISTEN_THRESHOLD} GROUP BY ALL ORDER BY day""").fetchall()
    daily = pl.DataFrame(daily, schema=["day", "is_organic", "n"], orient="row")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for flag, color, label in [(1, ORG, "Organic"), (0, REC, "Recommendation-driven")]:
        d = daily.filter(pl.col("is_organic") == flag)
        smooth = d["n"].rolling_mean(7, min_samples=1) / 1e3
        ax.plot(d["day"], smooth, color=color, lw=2, label=label)
    ax.axvline(TEST_TIMESTAMP / DAY, color=TEXT, lw=1, ls="--")
    ax.text(TEST_TIMESTAMP / DAY - 3, ax.get_ylim()[0] + 2, "test day", ha="right", va="bottom", color=TEXT)
    ax.set(xlabel="Day", ylabel="Listen+ events per day (thousands,\n7-day average)",
           title="Both sources are present over the whole period")
    ax.legend(loc="upper left")
    save(fig, "fig5_daily_listens_by_source.png")

    # Fig 6: popularity of listened tracks by source
    pop = train.group_by("item_id").len().rename({"len": "pop"})
    tp = train.join(pop, on="item_id")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    summary = []
    for flag, color, label in [(1, ORG, "Organic"), (0, REC, "Recommendation-driven")]:
        v = np.sort(tp.filter(pl.col("is_organic") == flag)["pop"].to_numpy())
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, lw=2, label=label)
        summary.append({"source": label, "median_track_popularity": float(np.median(v)),
                        "mean_track_popularity": float(v.mean())})
    pl.DataFrame(summary).write_csv(STATS / "popularity_by_source.csv")
    ax.set_xscale("log")
    ax.set(xlabel="Training popularity of the listened track (log)", ylabel="Share of listens (cumulative)",
           title="Organic and recommended listens hit similarly popular tracks")
    ax.title.set_fontsize(10)
    ax.legend(loc="upper left")
    save(fig, "fig6_popularity_by_source.png")

    (STATS / "quality_checks.json").write_text(json.dumps(quality, indent=2, default=float))
    with pl.Config(tbl_cols=10, float_precision=4):
        print(events)
    print(json.dumps(quality, indent=2, default=float))
    print(summary, pct)


if __name__ == "__main__":
    main()
