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

# --- Task 2: data + baselines ---
python download_data.py        # Yambda-50M flat files -> data/raw/ (not committed: listens.parquet is 369 MB)
python preprocess.py           # Listen+ filter, official time split, writes data/processed/
python dataset_stats.py        # Task 2 statistics -> results/stats/, figures 1-6 -> results/figures/
python popularity_baselines.py # Random, MostPop, DecayPop on T-all / T-org / T-rec
python als_baseline.py tune    # iALS grid on the validation day (~10 min on 2 CPU cores)
python als_baseline.py         # final iALS on the test day
python metrics.py              # self-check of the metric code on a hand-computed example

# --- RQ1: evaluation target provenance ---
python itemknn_baseline.py tune
python itemknn_baseline.py
python bpr_baseline.py tune
python bpr_baseline.py
python rq1_paired.py           # pairwise bootstraps + same-user crossover
python plot_rq1.py             # RQ1 figures

# --- RQ2: training-data composition (C1-C4) ---
python build_conditions.py     # C1, C2, C3 (x3 seeds), C4-w025, C4-w050
python rq2_als.py              # iALS on all conditions
python rq2_itemknn.py          # ItemKNN on all conditions
python rq2_bpr.py              # BPR on C1, C2, C3 (no C4 -- see Deviations)
python rq2_compare.py --model ials
python rq2_compare.py --model itemknn
python rq2_compare.py --model bpr
python rq2_error_analysis.py   # per-user C1 vs C2 error analysis (iALS)
python plot_rq2.py             # RQ2 figures
```

## What each step does

| Script | What it does |
|---|---|
| `config.py` | Split constants copied from the official Yambda code (`benchmarks/yambda/constants.py`) |
| `preprocess.py` | Keeps Listen+ (`played_ratio_pct >= 50`). Global temporal split: train before the 30-min gap, test = last day (`timestamp >= 25,913,600`). A second "tune" split holds out the day before the test day for hyperparameter tuning. Test/validation users must appear in training. |
| `metrics.py` | Port of the official NDCG@k, Recall@k, Coverage@k. Checked against the official PyTorch code on MostPop, DecayPop and iALS for all three target sets (identical to 4 decimals) |
| `popularity_baselines.py` | Random, MostPop, DecayPop (half-life tuned on the validation day by NDCG@100) |
| `als_baseline.py` | iALS (implicit library, CPU, 64 factors) |
| `itemknn_baseline.py` | ItemKNN (implicit `CosineRecommender`, item-based, `hours=0` binary; see Deviations) |
| `bpr_baseline.py` | BPR (implicit, CPU; 8-config grid, best iteration=50) |
| `rq1_paired.py` | Bootstrap CIs for the RQ1 flip (iALS/ItemKNN/BPR vs each other and DecayPop) and same-user organic-minus-rec crossover |
| `plot_rq1.py` | RQ1 accuracy bar chart + same-user crossover plot |
| `build_conditions.py` | Builds C1, C2, C3 (x3 seeds), C4-w025, C4-w050 into `data/processed/conditions/` + `eligible_test_users.npy` |
| `rq2_als.py` / `rq2_itemknn.py` / `rq2_bpr.py` | Train each model on each condition; evaluate on T-all/T-org/T-rec; save bootstrap-ready ranked lists |
| `rq2_compare.py` | Paired bootstrap across conditions for one model (`--model ials\|itemknn\|bpr`) |
| `rq2_error_analysis.py` | Per-user C1 vs C2 NDCG@10 on T-org, quartiles of organic share, top-10 gains/losses |
| `plot_rq2.py` | RQ2 accuracy bar chart + bootstrap forest plot |

Target sets: **T-all** = all Listen+ events on the test day, **T-org** = only organic ones, **T-rec** = only recommendation-driven ones.

## Headline results

**RQ1 — the ranking flips across target provenance.** On T-org, ItemKNN beats iALS by 60% NDCG@10 (Δ = +0.0175, 95% CI [+0.0128, +0.0224]); on T-rec, iALS beats ItemKNN by 46% (Δ = −0.0133, 95% CI [−0.0165, −0.0104]). T-all puts them only 11.5% apart. Three flip pairs confirmed (ItemKNN vs iALS, BPR vs ItemKNN, BPR vs DecayPop). The class split is clean — neighbourhood and popularity models prefer organic targets, factorisation models prefer recommendation-driven targets.

**RQ2 — training-data composition is a data-type effect, not a data-amount effect.** Organic-only training (C2) improves T-org accuracy by +35% (iALS) / +27% (ItemKNN) / +15% (BPR) and degrades T-rec by ~50% for all three. The size-matched random control (C3) is no better than C1 on T-org, so removing recommendation-driven events, not removing data, is what helps. T-all hides the effect. Down-weighting rec events (C4-w025) is a compromise: best condition on T-all for iALS, but it still costs rec-target accuracy.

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
- **ItemKNN is item-based cosine** (`implicit` `CosineRecommender`, `hours=0` binary), not the official Yambda user-based time-decay ItemKNN. The proposal specified "ItemKNN" without fixing the variant. RQ1 uses counts per (uid, item_id) pair; RQ2 uses binary weights (from the condition files). RQ1 ItemKNN C1 T-org = 0.0468; RQ2 ItemKNN C1 T-org = 0.0273. Comparisons within each section are consistent; direct comparison across sections is not.
- **BPR has no C4 (weighted) condition** — implicit's BPR uses a ranking loss over binary interactions and does not natively support sample weights. The proposal §8.2 specifies weights enter iALS and ItemKNN, not BPR.
- **RQ2 hyperparameters are fixed at each model's C1 values** (iALS 64/0.1/1.0/30/42; ItemKNN hours=0; BPR 50/0.01/0.01). Per-condition tuning on the validation day (proposal §8.4 step 4) is deferred to Phase 2.
- **RQ2 applies the "fair-comparison filter"** (proposal §6): only test users with at least one organic training event (4,463 of 4,599; 136 removed). RQ1 does not apply this filter.