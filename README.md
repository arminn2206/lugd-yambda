# Organic vs. Recommendation-Driven Feedback on Yambda-50M

LUGD course project (ETF Sarajevo, 2026/27): Armin Memišević, Kanita Tafro.

Does it matter, for training and evaluating recommenders, whether a logged listen was **organic**
(the user found the track) or **recommendation-driven** (the track came from the personalised feed or
playlists)? Yambda-50M marks every event with an `is_organic` flag (1 = organic, 0 = recommendation-driven).

## Repository layout

```
src/        all code (run order below)
results/    stats/ (Task 2 tables), baselines/ (model results), figures/
docs/       project proposal and checkpoint 1 slides + script
data/       created by the scripts; not committed (raw/ = downloaded files, processed/ = split)
```

## How to run

```bash
pip install -r requirements.txt
cd src
python download_data.py        # Yambda-50M flat files -> data/raw/ (not committed: listens.parquet is 369 MB)
python preprocess.py           # Listen+ filter, official time split, writes data/processed/
python dataset_stats.py        # Task 2 statistics -> results/stats/, figures 1-6 -> results/figures/
python popularity_baselines.py # Random, MostPop, DecayPop on T-all / T-org / T-rec
python als_baseline.py tune    # iALS grid on the validation day (~10 min on 2 CPU cores)
python als_baseline.py         # final iALS on the test day
python rq1_paired.py           # paired bootstrap checks
python plot_results.py         # figure 7
python metrics.py              # self-check of the metric code on a hand-computed example
```

## What each step does

| Script | What it does |
|---|---|
| `config.py` | Split constants copied from the official Yambda code (`benchmarks/yambda/constants.py`) |
| `preprocess.py` | Keeps Listen+ (`played_ratio_pct >= 50`). Global temporal split: train before the 30-min gap, test = last day (`timestamp >= 25,913,600`). A second "tune" split holds out the day before the test day for hyperparameter tuning. Test/validation users must appear in training. |
| `metrics.py` | Port of the official NDCG@k, Recall@k, Coverage@k. Checked against the official PyTorch code on MostPop, DecayPop and iALS for all three target sets (identical to 4 decimals) |
| `popularity_baselines.py` | Random, MostPop, DecayPop (half-life tuned on the validation day by NDCG@100) |
| `als_baseline.py` | iALS (implicit library, CPU, 64 factors) |
| `rq1_paired.py` | Same-user comparison of T-org vs T-rec, and iALS vs DecayPop per target set, with 95% bootstrap intervals |

Target sets: **T-all** = all Listen+ events on the test day, **T-org** = only organic ones, **T-rec** = only recommendation-driven ones.

## Reproduction check (T-all, pre-bug-fix metric version used in the paper)

The official metric code had two bugs fixed after publication (Recall denominator, NDCG averaging).
With the paper's version our numbers match Table 6 of the Yambda paper:

| Model | NDCG@10 ours / paper | NDCG@100 ours / paper | Recall@10 ours / paper | Recall@100 ours / paper | Coverage@100 ours / paper |
|---|---|---|---|---|---|
| MostPop | 0.0186 / 0.0186 | 0.0249 / 0.0249 | 0.0064 / 0.0064 | 0.0321 / 0.0321 | 0.0002 / 0.0002 |
| DecayPop | 0.0260 / 0.0260 | 0.0322 / 0.0323 | 0.0122 / 0.0122 | 0.0479 / 0.0479 | 0.0002 / 0.0002 |
| iALS | 0.0408 / 0.0407 | 0.0642 / 0.0642 | 0.0130 / 0.0128 | 0.0803 / 0.0808 | 0.0156 / 0.0156 |

All other tables use the current (fixed) official metric definitions.

## Known deviations from the official setup
- iALS: CPU version with a 6-point grid (iterations 10/30 × regularization 0.01/0.1/1) instead of the GPU version with Optuna. The test numbers still match the paper (table above).
- The first grid run of `als_baseline.py` was stopped by an out-of-memory kill in its final step; `results/baselines/ials_tuning.json` was written from that run's printed log, then the final model was trained. Rerunning `python als_baseline.py tune` regenerates it. ALS training is multi-threaded, so a rerun can differ slightly in the last decimals.
- Random baseline samples from all training items (the official code's `randint(0, n-1)` never picks the last item) and uses a different random seed, so its coverage differs slightly (0.7678 vs 0.7692).
- 225,625 exact duplicate rows exist in listens (0.49%). They are kept, as in the official code.
