# Checkpoint 2 results (15 Dec 2026)

All numbers computed on Yambda-50M with the scripts in `src/`. Metric definitions = current official Yambda code.

## Task 2: data

| Event type | Events | Users | Tracks | Organic share |
|---|---|---|---|---|
| Listens | 46,467,212 | 9,238 | 877,168 | 51.66% |
| Likes | 881,456 | 8,283 | 181,304 | 56.97% |
| Dislikes | 107,776 | 5,951 | 53,413 | 51.95% |
| Unlikes | 312,972 | 6,406 | 117,953 | 94.72% |
| Undislikes | 21,033 | 2,911 | 15,399 | 88.95% |

All five files: 47,790,449 events, 10,000 users.

**Split (Listen+ only):**

| Split | Listen+ events | Users | Tracks | Organic share |
|---|---|---|---|---|
| Train (300 days, before the gap) | 29,280,230 | 9,208 | 629,298 | 47.98% |
| Test (last day) | 157,695 | 4,599 | 55,057 | 46.78% |

**Test-day users:**
- 3,238 have an organic target.
- 2,858 have a recommendation-driven target.
- 1,497 have both.

**Data quality:**
- No missing values.
- 225,625 exact duplicate listen rows (0.49%), kept as in the official code.
- 0.47% of listens have `played_ratio_pct` above 100 (maximum 159).
- Timestamps run from 0 to 26,000,000 seconds (300.9 days), always multiples of 5.
- 63.4% of listens are Listen+.
- 1.24% of test events are on tracks never seen in training.

**Potential biases:**
- **Long tail.** The top 1% of tracks receive 43% of training Listen+ events; the top 20% receive 93%.
- **Users differ a lot in how they listen.** The organic share of a user's training Listen+ events is 7.3% at the 10th percentile, 53.9% at the median and 98.8% at the 90th percentile.
- **Organic and recommendation-driven listens hit similarly popular tracks.** Median track popularity is 593 for organic vs 620 for recommendation-driven. So removing recommendation-driven events is not expected to reduce popularity bias by itself.

## Reproduction of the official baselines

Our MostPop, DecayPop and iALS results match Table 6 of the Yambda paper when the paper's (pre-bug-fix) metric version is used. The table is in the README.

## First RQ1 result (training condition C1 = all Listen+)

| Model | Target set | Users | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 | Coverage@100 |
|---|---|---|---|---|---|---|---|
| MostPop | T-all | 4,599 | 0.0172 | 0.0216 | 0.0159 | 0.0327 | 0.0002 |
| DecayPop | T-all | 4,599 | 0.0250 | 0.0313 | 0.0250 | 0.0486 | 0.0002 |
| iALS | T-all | 4,599 | 0.0374 | 0.0531 | 0.0366 | 0.0823 | 0.0156 |
| MostPop | T-org | 3,238 | 0.0169 | 0.0225 | 0.0168 | 0.0377 | 0.0002 |
| DecayPop | T-org | 3,238 | 0.0256 | 0.0356 | 0.0273 | 0.0624 | 0.0002 |
| iALS | T-org | 3,238 | 0.0293 | 0.0455 | 0.0291 | 0.0773 | 0.0156 |
| MostPop | T-rec | 2,858 | 0.0102 | 0.0161 | 0.0100 | 0.0276 | 0.0002 |
| DecayPop | T-rec | 2,858 | 0.0144 | 0.0223 | 0.0153 | 0.0390 | 0.0002 |
| iALS | T-rec | 2,858 | 0.0288 | 0.0471 | 0.0294 | 0.0797 | 0.0156 |

Random gets NDCG and Recall of about 0.0001 on every set. The DecayPop half-life was tuned on the validation day for each target set, and every set chose 2 hours.

**How much better iALS is than DecayPop** (paired bootstrap over users, 95% interval):

| Target set | NDCG@10 gain | 95% CI | NDCG@100 gain | 95% CI |
|---|---|---|---|---|
| T-all | +50% | +0.0092 to +0.0159 | +70% | +0.0191 to +0.0245 |
| T-org | **+14%** | **−0.0003 to +0.0077** (not significant) | +28% | +0.0063 to +0.0134 |
| T-rec | **+100%** | +0.0111 to +0.0178 | +111% | +0.0221 to +0.0275 |

**Same 1,497 users, organic minus recommendation-driven NDCG:**

| Model | NDCG@10 difference | 95% CI | NDCG@100 difference | 95% CI |
|---|---|---|---|---|
| MostPop | +0.0076 | +0.0036 to +0.0118 | +0.0055 | +0.0018 to +0.0090 |
| DecayPop | +0.0124 | +0.0075 to +0.0177 | +0.0138 | +0.0092 to +0.0187 |
| iALS | −0.0014 | −0.0072 to +0.0037 | −0.0067 | −0.0113 to −0.0016 |

**Interpretation (preliminary):**
- On each full target set the order of the averages is the same: iALS > DecayPop > MostPop > Random. But on organic targets at NDCG@10 the iALS-vs-DecayPop difference is not significant, and on the 1,497 users who have both target types DecayPop is even slightly ahead of iALS on organic targets at NDCG@10 (0.0272 vs 0.0253; difference −0.0018, 95% CI −0.0078 to +0.0038, so not significant either way). So whether the leaderboard changes on organic targets is still open; ItemKNN and BPR will make this clearer.
- The gap is not the same:
  - On recommendation-driven targets, iALS is about twice as good as the popularity baseline.
  - On organic targets, its advantage at NDCG@10 is small and not statistically significant.
- Popularity models predict organic listens better than recommendation-driven ones, even for the same users. iALS does not: at NDCG@10 there is no significant difference, and at NDCG@100 it is significantly better on recommendation-driven listens.
- This fits the hypothesis that part of iALS's measured advantage comes from predicting what the old recommender would show. It does not prove it.

**Caveats:**
- Only one test day.
- Only one personalised model so far (ItemKNN and BPR are still missing).
- iALS was tuned with a small CPU grid on T-all only. The proposal says to tune on the same target type that is evaluated; that is still to do.
- The proposal's "fair comparison" filter (only users with at least one organic training event; removes 136 of 4,599 test users) is not applied yet. It matters for comparing training conditions (RQ2), not for these C1-only results.
- Absolute values are not comparable across target sets, because the user groups and the number of targets per user differ. Compare models within a set, or use the same-user table.

## Next steps
1. ItemKNN and BPR in condition C1 → a fuller RQ1 leaderboard.
2. Conditions C2 (organic only), C3 (size-matched random, 3 seeds) and C4 (weighted) → RQ2.
3. ARP and APLT, plus the analysis by user groups → RQ3.
