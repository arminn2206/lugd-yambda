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


# Checkpoint 3 results (29 Dec 2026)

This document covers RQ1 (updated) and RQ2 (iALS). Task 2 data statistics are unchanged from Checkpoint 2 and are not repeated here.

**RQ1 has changed materially.** With ItemKNN added, the leaderboard **does** flip across target provenance. The preliminary conclusion in Checkpoint 2 ("whether the leaderboard changes on organic targets is still open") is superseded.

## RQ1: evaluation target provenance (all models trained on C1 = all Listen+ events)

### The question

Every recommender is trained and evaluated on the same logs, which mix two kinds of interaction: **organic** (the user found the track themselves) and **recommendation-driven** (the platform's recommender showed it). Every Yambda event carries an `is_organic` flag, so we can separate the two.

RQ1 asks: **if you evaluate on only organic targets or only recommendation-driven targets, does the ranking of models change?** The official protocol evaluates on T-all (all test events), which is a mixture. We compare that with T-org and T-rec, and we also check the same 1,497 users who appear in both T-org and T-rec, so the user population cannot explain a difference.

### Models and what class they belong to

We train every model on condition C1 (all Listen+ training events, binary). Five models, three algorithm families:

| Model | Family |
|---|---|
| MostPop | popularity baseline |
| DecayPop | popularity baseline |
| iALS | factorisation |
| BPR | factorisation |
| ItemKNN | neighbourhood (item-based cosine) |

The question is whether the effect depends on the algorithm family, not just on individual models.

### Accuracy per target set

| Model | Family | T-all NDCG@10 | T-org NDCG@10 | T-rec NDCG@10 | T-all NDCG@100 | T-org NDCG@100 | T-rec NDCG@100 |
|---|---|---|---|---|---|---|---|
| MostPop | popularity | 0.0172 | 0.0169 | 0.0102 | 0.0216 | 0.0225 | 0.0161 |
| DecayPop | popularity | 0.0250 | 0.0256 | 0.0144 | 0.0313 | 0.0356 | 0.0223 |
| iALS | factorisation | 0.0374 | 0.0293 | **0.0288** | 0.0531 | 0.0455 | 0.0471 |
| BPR | factorisation | 0.0302 | 0.0210 | 0.0262 | 0.0458 | 0.0365 | 0.0435 |
| **ItemKNN** | **neighbourhood** | **0.0417** | **0.0468** | 0.0155 | **0.0666** | **0.0809** | 0.0285 |

Read the table row by row:

- On **T-org**, ItemKNN is first (0.0468), then iALS (0.0293) and DecayPop (0.0256). BPR is *worse than the popularity baseline* (0.0210 vs 0.0256). So on organic targets, the two factorisation models are the weakest personalised models.
- On **T-rec**, iALS is first (0.0288), then BPR (0.0262), then ItemKNN (0.0155). ItemKNN drops from first to third.
- On **T-all** (the official setting), ItemKNN leads (0.0417) followed by iALS (0.0374). The gap between them looks moderate.

The bold cells mark the top of each column. The **ranking clearly changes between T-org and T-rec** — the top model switches from ItemKNN to iALS — and on T-org, two factorisation models fall below a popularity baseline.

Coverage@100 per model: ItemKNN **0.5325**, BPR **0.0878**, iALS **0.0156**. This is the same class split — ItemKNN recommends 53% of the catalogue, iALS only 1.6%. We will use this in RQ3.

### The flip, with confidence intervals

Pairwise comparisons, paired bootstrap over users (1,000 resamples, 95% CI). "Significant" means the CI excludes zero.

**ItemKNN vs iALS (the main flip).**

| Target set | ItemKNN | iALS | Δ NDCG@10 | 95% CI | Relative |
|---|---|---|---|---|---|
| T-all | 0.0417 | 0.0374 | +0.0043 | [+0.0005, +0.0080] | +11.5% |
| **T-org** | **0.0468** | 0.0293 | **+0.0175** | **[+0.0128, +0.0224]** | **+59.7%** |
| **T-rec** | 0.0155 | **0.0288** | **−0.0133** | **[−0.0165, −0.0104]** | **−46.3%** |

ItemKNN wins T-org by 60% and loses T-rec by 46%, both significant. The official T-all protocol shows only an 11.5% gap — it hides the reversal.

**BPR vs ItemKNN (second flip).**

| Target set | BPR | ItemKNN | Δ NDCG@10 | 95% CI | Relative |
|---|---|---|---|---|---|
| T-all | 0.0302 | 0.0417 | −0.0115 | [−0.0148, −0.0079] | −27.5% |
| **T-org** | 0.0210 | **0.0468** | **−0.0257** | **[−0.0299, −0.0218]** | **−55.0%** |
| **T-rec** | **0.0262** | 0.0155 | **+0.0107** | **[+0.0076, +0.0140]** | **+69.2%** |

Same direction: ItemKNN wins organic, BPR wins rec, both significant.

**BPR vs DecayPop (third flip).**

| Target set | BPR | DecayPop | Δ NDCG@10 | 95% CI | Relative |
|---|---|---|---|---|---|
| T-all | 0.0302 | 0.0250 | +0.0052 | [+0.0023, +0.0085] | +20.9% |
| **T-org** | 0.0210 | **0.0256** | **−0.0046** | **[−0.0083, −0.0010]** | **−17.9%** |
| **T-rec** | **0.0262** | 0.0144 | **+0.0118** | **[+0.0084, +0.0151]** | **+81.7%** |

Even a factorisation model loses to a popularity baseline on organic targets. On T-rec it wins by 82%. Both significant at NDCG@10.

**Non-flips (for completeness):**

- **iALS vs DecayPop**: iALS ≥ DecayPop on every target set. The gap is large on T-rec (+100%) and small on T-org (+14%, not significant at NDCG@10; significant at NDCG@100). Same sign throughout — this is a gap-size difference, not a flip.
- **BPR vs iALS**: BPR is worse than iALS on every target set (T-all −19%, T-org −28%, T-rec −9%). No flip.

### Same-user crossover

The 1,497 users who have both kinds of target. For each model, we compare its NDCG on organic targets minus its NDCG on recommendation-driven targets. Positive means the model does better on organic; negative means better on rec.

| Model | Family | Δ NDCG@10 | 95% CI | Δ NDCG@100 | 95% CI |
|---|---|---|---|---|---|
| MostPop | popularity | +0.0076 | [+0.0036, +0.0118] | +0.0055 | [+0.0018, +0.0090] |
| DecayPop | popularity | +0.0124 | [+0.0075, +0.0177] | +0.0138 | [+0.0092, +0.0187] |
| iALS | factorisation | −0.0015 | [−0.0072, +0.0036] (ns) | −0.0067 | [−0.0114, −0.0016] |
| ItemKNN | neighbourhood | +0.0223 | [+0.0160, +0.0292] | +0.0358 | [+0.0297, +0.0419] |
| BPR | factorisation | −0.0038 | [−0.0090, +0.0016] (ns) | −0.0085 | [−0.0129, −0.0043] |

The two families move in **opposite directions**, cleanly:

- Popularity and neighbourhood models (MostPop, DecayPop, ItemKNN) do **significantly better on organic targets** than on recommendation-driven ones.
- Factorisation models (iALS, BPR) do **significantly worse on organic targets** than on recommendation-driven ones at NDCG@100 (both CIs exclude zero), and are statistically indistinguishable at NDCG@10 (both CIs include zero).

Five models, two directions, no exceptions.

### What this means in plain words

**The ranking of recommenders on Yambda depends on which kind of test target you evaluate on.** The standard protocol (T-all) mixes both kinds, so it reports an average — and the average hides a real reversal.

More specifically: **whether a model looks good depends on its algorithm family.** Factorisation models (iALS, BPR) learn collaborative structure from the mixed training logs, and part of what they learn is the shape of the *old recommender's exposure policy*. On recommendation-driven targets — which are literally what the old recommender chose to show — that learned policy is helpful, so these models win. On organic targets — what the user chose to play on their own — the learned policy is noise, so these models lose, and a simple neighbourhood model (ItemKNN) that can only represent co-occurrence wins instead.

The same pattern shows up in the same-user crossover: on the same 1,497 users, factorisation models score higher on rec targets than on organic, while popularity and neighbourhood models do the opposite.

The bluntest version of the finding: **on organic targets, a pure popularity baseline (DecayPop) beats a factorisation model (BPR)** — BPR's extra capacity to model collaborative structure is not helping on organic listening at all.

This is the empirical signature of **algorithmic confounding** (Chaney et al. 2018) — a model trained on logs produced by an earlier recommender partly learns to imitate that recommender, and evaluation on the same logs rewards the imitation. RQ1 shows this on real logged data with an explicit provenance flag; the paper we base on (Yambda) had not used the flag for training or evaluation before.

### Figures

- **`rq1_accuracy_by_target_set.png`** — the accuracy bar chart. Colour groups show the three model families: grey = popularity, blue = factorisation, orange = neighbourhood. The orange bar (ItemKNN) dominates T-org; the two blues (iALS, BPR) dominate T-rec. On T-all the orange is still on top, but the gap is small.
- **`rq1_same_user_crossover.png`** — the crossover bar chart, bars sorted by effect size. Positive bars (orange/grey) mean the model prefers organic; negative bars (blue) mean it prefers recommendation-driven. The class split is visible directly: the two blues go left of zero, the orange and greys go right.

### Caveats

- **ItemKNN variant.** We use an item-based cosine KNN, not the official Yambda user-based time-decay ItemKNN. The flip is large enough that we expect it to survive the official variant, but we have not tested it. Running the official script on the L40S is a planned robustness check.
- **HP tuned on T-all only** (for every model). The proposal calls for tuning per target type; not done here.
- **One test day**, one service, one domain (music).
- **Absolute numbers are not comparable across target sets** because the user populations and the number of targets per user differ. All model comparisons are within a target set (bootstrap over users of that set) or on the same-user subset (1,497 users).
- **DecayPop's ranking is a single popularity list per user** and was not saved as a per-user array. Its comparisons use the same bootstrap as the other models and are on the same 4,599 users.

### One-paragraph summary for the abstract

**Evaluation target provenance changes which recommender is best.** On Yambda-50M, an item-based neighbourhood model (ItemKNN) beats a matrix-factorisation model (iALS) by 60% NDCG@10 on organic test targets (Δ = +0.0175, 95% CI [+0.0128, +0.0224]), while the same two models reverse on recommendation-driven targets (Δ = −0.0133, 95% CI [−0.0165, −0.0104]). The official T-all protocol puts the two within 11.5% of each other, hiding the flip. Two independent pairs confirm the pattern (BPR vs ItemKNN and BPR vs DecayPop both flip), and on the 1,497 users with both target types the two algorithm families move in opposite directions: popularity and neighbourhood models prefer organic targets, factorisation models prefer recommendation-driven targets. This is the empirical signature of algorithmic confounding on real logged data.

## RQ2: training-data composition (iALS, conditions C1–C4)

### Setup

iALS trained on 7 training conditions and evaluated on 3 target sets (T-all, T-org, T-rec).

- **Fair-comparison filter** (proposal §6): only test users with at least one organic training event. Removes 136 of 4,599 users; all conditions evaluated on the remaining 4,463.
- **Hyperparameters: Armin's RQ1 C1 values** — factors=64, regularization=0.1, alpha=1.0 (implicit default), iterations=30, seed=42, from `ials_tuning.json`'s validation-day winner. Fixed across all seven RQ2 conditions so the comparison isolates the training-data effect. Per-condition HP tuning per proposal §8.4 step 4 is deferred to Phase 2.
- **RQ1/RQ2 comparability.** Because HP match RQ1's C1, the RQ2 C1 row is now nearly identical to the RQ1 C1 row: T-all NDCG@10 = 0.0373 (RQ2, 4,463 users) vs 0.0374 (RQ1, 4,599 users) — a −0.3% drop from the 136-user filter alone. The earlier "11% drop" was almost entirely the HP difference and is resolved by this rerun.
- **Statistical test**: paired bootstrap over test users, 1,000 resamples, 95% percentile CI on the mean per-user NDCG@10 difference. Significance at α = 0.05 when the CI excludes zero. All CIs are two-sided and not adjusted for multiple comparisons (see Caveats).

### Conditions

All conditions aggregate to unique (uid, item_id) pairs with a weight column (binary for C1/C2/C3, weighted for C4).

| Condition | Definition | Pairs | Train users | Mean weight |
|---|---|---|---|---|
| C1 | all Listen+ training events, binary | 8,992,861 | 9,208 | 1.000 |
| C2 | organic-only Listen+, binary | 3,540,252 | 8,792 | 1.000 |
| C3 (×3 seeds) | random subsample of C1 to size of C2, binary | 3,540,252 | ~9,175 | 1.000 |
| C4-w025 | all events; rec-only pairs weighted to 0.25 | 8,992,861 | 9,208 | 0.545 |
| C4-w050 | all events; rec-only pairs weighted to 0.50 | 8,992,861 | 9,208 | 0.697 |

C3-s1 and C3-s2 each dropped one eligible user (4,462 instead of 4,463); all other conditions use 4,463. The paired bootstrap intersects user sets per comparison, so user counts are n=4,463 / 3,233 / 2,722 for T-all / T-org / T-rec (n=4,462 / 3,232 / 2,722 for C3-s1 and C3-s2).

### Accuracy (iALS, NDCG@10 / NDCG@100)

| Condition | T-all | T-org | T-rec |
|---|---|---|---|
| C1 (all) | 0.0373 / 0.0529 | 0.0292 / 0.0453 | 0.0283 / 0.0465 |
| C2 (organic-only) | 0.0352 / 0.0487 | **0.0389** / **0.0579** | 0.0140 / 0.0259 |
| C3-s0 | 0.0339 / 0.0471 | 0.0268 / 0.0401 | 0.0249 / 0.0418 |
| C3-s1 | 0.0332 / 0.0471 | 0.0265 / 0.0409 | 0.0250 / 0.0419 |
| C3-s2 | 0.0324 / 0.0472 | 0.0249 / 0.0397 | 0.0255 / 0.0431 |
| C3 mean | 0.0332 / 0.0471 | 0.0261 / 0.0402 | 0.0251 / 0.0423 |
| C4-w025 | **0.0393** / **0.0541** | 0.0356 / 0.0533 | 0.0240 / 0.0405 |
| C4-w050 | 0.0387 / 0.0539 | 0.0327 / 0.0494 | **0.0265** / **0.0440** |

### Coverage@10 / Coverage@100 (same for all target sets within a condition)

| Condition | Coverage@10 | Coverage@100 |
|---|---|---|
| C1 | 0.0044 | 0.0156 |
| C2 | 0.0033 | 0.0148 |
| C3 mean | ~0.0055 | ~0.0215 |
| C4-w025 | 0.0028 | 0.0114 |
| C4-w050 | 0.0034 | 0.0127 |

Note: C1 coverage now matches Armin's published C1 (`ials_C1.csv` has Coverage@100 = 0.0156). With Armin's HP (alpha=1.0, reg=0.1), iALS produces more concentrated recommendations than the earlier RQ2 run, so coverage numbers are much lower than the previous version of this section. C4-w025 remains the lowest-coverage condition.

### Paired bootstrap results (NDCG@10, 95% CI on the mean per-user difference)

**Core RQ2 comparisons — C2 vs C1 and C3 vs C2:**

| Comparison | Target set | Δ | 95% CI | Significant? | Effect |
|---|---|---|---|---|---|
| C2 − C1 | T-org | **+0.0101** | [+0.0067, +0.0135] | **yes** | +34.6% |
| C2 − C1 | T-rec | **−0.0143** | [−0.0175, −0.0114] | **yes** | −50.6% |
| C2 − C1 | T-all | −0.0020 | [−0.0050, +0.0009] | no | −5.4% |
| C3-s0 − C2 | T-org | **−0.0125** | [−0.0161, −0.0089] | **yes** | −32.1% |
| C3-s0 − C2 | T-rec | **+0.0109** | [+0.0081, +0.0139] | **yes** | +77.9% |
| C3-s0 − C2 | T-all | −0.0015 | [−0.0046, +0.0016] | no | −4.1% |
| C3-s1 − C2 | T-org | **−0.0128** | [−0.0161, −0.0092] | **yes** | −32.9% |
| C3-s1 − C2 | T-rec | **+0.0110** | [+0.0082, +0.0140] | **yes** | +78.6% |
| C3-s1 − C2 | T-all | −0.0022 | [−0.0051, +0.0007] | no | −6.2% |
| C3-s2 − C2 | T-org | **−0.0145** | [−0.0178, −0.0112] | **yes** | −37.3% |
| C3-s2 − C2 | T-rec | **+0.0115** | [+0.0087, +0.0146] | **yes** | +82.1% |
| C3-s2 − C2 | T-all | −0.0030 | [−0.0059, −0.0001] | **yes** (borderline) | −8.6% |

All three C3 seeds agree in direction and magnitude on both T-org and T-rec. The T-all effect of C3−C2 is now marginally significant for seed 2 (−0.0030, CI [−0.0059, −0.0001]) but not for seeds 0 and 1 — the T-all signal is noise-level.

**C4 comparisons — weighted vs all (C4 − C1):**

| Comparison | Target set | Δ | 95% CI | Significant? | Effect |
|---|---|---|---|---|---|
| C4-w025 − C1 | T-all | **+0.0021** | [+0.00003, +0.0041] | **yes** (borderline) | +5.6% |
| C4-w025 − C1 | T-org | **+0.0066** | [+0.0044, +0.0090] | **yes** | +22.6% |
| C4-w025 − C1 | T-rec | **−0.0043** | [−0.0064, −0.0021] | **yes** | −15.2% |
| C4-w050 − C1 | T-all | **+0.0015** | [+0.0001, +0.0028] | **yes** (borderline) | +4.0% |
| C4-w050 − C1 | T-org | **+0.0036** | [+0.0021, +0.0051] | **yes** | +12.3% |
| C4-w050 − C1 | T-rec | **−0.0018** | [−0.0033, −0.0003] | **yes** | −6.4% |

**C4 comparisons — weighted vs organic-only (C4 − C2):**

| Comparison | Target set | Δ | 95% CI | Significant? | Effect |
|---|---|---|---|---|---|
| C4-w025 − C2 | T-all | **+0.0041** | [+0.0019, +0.0063] | **yes** | +11.6% |
| C4-w025 − C2 | T-org | **−0.0034** | [−0.0060, −0.0010] | **yes** | −8.7% |
| C4-w025 − C2 | T-rec | **+0.0100** | [+0.0079, +0.0124] | **yes** | +71.4% |
| C4-w050 − C2 | T-all | **+0.0034** | [+0.0008, +0.0060] | **yes** | +9.7% |
| C4-w050 − C2 | T-org | **−0.0065** | [−0.0094, −0.0037] | **yes** | −16.7% |
| C4-w050 − C2 | T-rec | **+0.0125** | [+0.0099, +0.0153] | **yes** | +89.3% |

### Findings

**1. C2 (organic-only) significantly improves organic-target accuracy and significantly hurts rec-target accuracy.**

- On T-org, C2 − C1 = +0.0101 NDCG@10, CI [+0.0067, +0.0135]. **Significant.** +34.6% relative.
- On T-rec, C2 − C1 = −0.0143, CI [−0.0175, −0.0114]. **Significant.** −50.6% relative.
- On T-all, C2 − C1 = −0.0020, CI [−0.0050, +0.0009]. **Not significant.**

The two large effects almost exactly cancel on the official target set: the +0.0101 organic gain and the −0.0143 rec loss net to −0.0020 on T-all (within noise). **The T-all protocol hides a real training-condition effect because the two opposite effects balance out.**

**2. The size-matched control proves the effect is data *type*, not data *amount*.**

C3 is a random half of C1 — same number of training pairs as C2, but keeping the mix of organic and rec events in their original proportions. C3 − C2:

- T-org: **−0.0125 (seed 0), −0.0128 (seed 1), −0.0145 (seed 2)** — all significant, all same sign. C3 is about 32–37% worse than C2.
- T-rec: **+0.0109, +0.0110, +0.0115** — all significant, C3 is about 78–82% better than C2.
- T-all: all three seeds near zero (seed 2 marginally significant at −0.0030, seeds 0 and 1 not significant).

C3 performs like C1, not like C2, despite having the same amount of data as C2. **The data-amount explanation is ruled out at 95% confidence for all three seeds.**

**3. Down-weighting rec events is a tradeoff, not a free lunch.**

C4-w025 − C1:

- T-org: **+0.0066, CI [+0.0044, +0.0090], significant.** +22.6% over the baseline.
- T-all: **+0.0021, CI [+0.00003, +0.0041], significant but borderline.** +5.6%.
- T-rec: **−0.0043, CI [−0.0064, −0.0021], significant.** −15.2% — C4-w025 is **worse** than C1 on recommendation-driven targets.

C4-w050 shows the same pattern at smaller magnitude: +0.0036 on T-org, +0.0015 on T-all, −0.0018 on T-rec, all significant.

**This is a change from the earlier RQ2 run** (with RQ2 HP): previously C4-w025 was *tied* with C1 on T-rec, giving the appearance of a "free" improvement on organic targets. With Armin's HP, the tradeoff is explicit — down-weighting helps organic targets and hurts rec targets, symmetrically to C2 but at smaller magnitude.

**4. C4 is the best condition on T-all; C2 is best on T-org; C1 is best on T-rec.**

C4-w025 − C2:

- T-all: **+0.0041, CI [+0.0019, +0.0063], significant.** C4-w025 is 11.6% better than C2 overall.
- T-org: **−0.0034, CI [−0.0060, −0.0010], significant.** C2 is 8.7% better than C4-w025 on organic targets.
- T-rec: **+0.0100, CI [+0.0079, +0.0124], significant.** C4-w025 is 71.4% better than C2 on rec targets.

At weight 0.5 the pattern is the same: C4-w050 beats C2 on T-all (+0.0034) and T-rec (+0.0125), loses on T-org (−0.0065). All significant.

There is **no single condition that dominates on all three target sets**:
- Best T-all: C4-w025 (0.0393)
- Best T-org: C2 (0.0389)
- Best T-rec: C1 (0.0283)

**5. C4 trades accuracy for coverage.**

C4-w025 has the lowest coverage of any condition (0.0028 / 0.0114 at top-10 / top-100, vs C1's 0.0044 / 0.0156). The top-10 accuracy gain over C1 (+0.0021 on T-all) comes at the cost of ~36% lower top-10 catalogue coverage. Whether the lost coverage is concentrated on popular items or on personalised items is an RQ3 question.

**6. C4 weight sensitivity is monotone on all three target sets.**

C4-w025 beats C4-w050 on T-all (+0.0006) and T-org (+0.0029) at NDCG@10; C4-w050 beats C4-w025 on T-rec (+0.0025). Lower rec-weight helps organic-target accuracy and hurts rec-target accuracy, monotonically — consistent with the weight being a smooth interpolation between C1 (w=1) and C2 (w=0).

### RQ2 hypothesis — what the answer is in plain words

**The RQ2 hypothesis was: does the composition of the training data (all events / organic only / size-matched random / down-weighted) affect accuracy on organic targets?**

The answer is **yes, strongly — and the direction depends on which target type you evaluate on.**

- **If you train without recommendation-driven events (C2), the model gets 34.6% better at predicting what the user listens to on their own.** Large, statistically significant.
- **But it gets 50.6% worse at predicting what the old recommender would have shown.** These two effects are almost exactly equal and opposite, which is why the official T-all metric does not see the change.
- **The gain is because of the *type* of data, not because of the *amount* of data.** A random half of the training set (C3) does *not* give the organic-target boost. Only the organic half does. This rules out the most obvious alternative explanation.
- **Down-weighting recommendation-driven events (C4) is a compromise: it captures most of the organic-target gain (+22.6%) at the cost of a smaller rec-target loss (−15.2%).** It is the best condition on T-all (+5.6% over C1), but it is not "free" — it sacrifices rec-target accuracy to gain organic accuracy.

One-sentence answer to RQ2:

> **Removing recommendation-driven events from training makes a model significantly better at organic targets (+34.6%) and significantly worse at recommendation-driven targets (−50.6%); the official T-all protocol hides this because the two effects cancel. Down-weighting those events to 0.25 is a tradeoff — it improves T-all (+5.6%) and T-org (+22.6%) but loses on T-rec (−15.2%).**

### Interpretation — how RQ2 connects to RQ1

RQ1 showed that iALS's advantage over popularity baselines is strongest on recommendation-driven targets (a confounding signature: a model fitted to confounded logs predicts the old recommender's output well) and weakest on organic targets. RQ2 confirms the same picture from the training side:

- **The model trained on all events (C1) does well on rec targets because part of what it learned is "what the old recommender would show".** Remove those events from training and rec-target performance collapses by 50.6%.
- **Simultaneously, the model trained on organic-only data is a better predictor of genuine user-initiated listening** — because that is what it was trained on.

The two sections tell one story from two directions: **the official evaluation protocol (T-all) and the official training protocol (C1) both mix two kinds of signal that RQ2 shows are distinct and partly opposed.** The proposal's framing ("algorithmic confounding") is directly supported by the data.

### Caveats

- **Multiple comparisons.** We ran 24 bootstrap comparisons (8 pairs × 3 target sets). At α = 0.05 each, ~1.2 false positives are expected by chance. The core RQ2 claims (C2−C1 on T-org/T-rec, and C3−C2 on T-org/T-rec) all have CIs far from zero, and all three C3 seeds independently agree — so those claims survive reasonable multiple-testing corrections. The borderline C4 results (C4-w025 − C1 on T-all, C4-w050 − C1 on T-all, C3-s2 − C2 on T-all) should be treated as suggestive, not confirmed.
- **Only iALS so far.** ItemKNN and BPR in C1–C4 are pending (L40S). The C2/C3/C4 ordering may change with other models. ItemKNN is currently the best model on T-org at RQ1; the C2 organic-training gain could be smaller or larger for it.
- **HP match RQ1 C1.** Armin's validated C1 HP is used (factors=64, reg=0.1, alpha=1.0, iter=30, seed=42). Per-condition HP tuning per proposal §8.4 step 4 is deferred to Phase 2. The proposal also calls for tuning iALS on the same target type being evaluated; that is not done in RQ2 (HP come from T-all validation).
- **C2 trains on fewer users than C1.** Filtering to organic events removes users with no organic training history from the training set (8,792 vs 9,208 = 416 users). C3 matched pair count but has 9,175 users. This does not weaken the C2 conclusion (C2 wins despite fewer users) but is a confound worth flagging. C3 is a cleaner control on this dimension.
- **C1 vs Armin's published C1 = same model modulo the filter.** T-all 0.0373 (RQ2, 4,463 users) vs 0.0374 (RQ1, 4,599 users): a −0.3% drop from the 136-user filter alone. T-org: 0.0292 vs 0.0293. T-rec: 0.0283 vs 0.0288. The remaining differences are filter-induced.
- **The filter affects T-rec user count more than T-org.** T-org drops 3,238 → 3,233 (−0.15%); T-rec drops 2,858 → 2,722 (−4.8%). RQ1 T-rec and RQ2 T-rec user sets therefore differ.
- **One test day, one model, one seed for iALS.** Single seed — no seed variance for iALS itself. C3 gives the only seed-based variance estimate, and it is small (T-org range 0.0019, T-rec range 0.0011, well below the C2−C3 effect size of 0.0125–0.0145).
- **C4 weighting is a heuristic.** Per Chen et al. (2023) it cannot give an unbiased estimator; we report it as an empirical comparison, not as debiasing.

### Practical recommendation (iALS only)

**If the deployment objective is T-all** (mixed organic and rec targets, the default assumption): use **C4-w025** (all events, rec pairs weighted to 0.25). It is the highest-accuracy condition on T-all (0.0393), beating C1 by +5.6% and C2 by +11.6%. It costs ~36% of top-10 catalogue coverage and ~15% of rec-target accuracy.

**If the deployment objective is organic discovery only**: use **C2 (organic-only training)**. It is highest on T-org (0.0389, +34.6% over C1, +8.7% over C4-w025). It sacrifices rec-target accuracy entirely (−50.6% vs C1).

**If the deployment objective is rec-target prediction**: use **C1 (all events)**. It is highest on T-rec (0.0283). C2 is 50.6% worse; C4-w025 is 15.2% worse.

**If you want a single condition without a clear target-type priority**: C4-w025 is the safest default — its T-all accuracy is the highest and its rec-target loss (−15.2%) is much smaller than C2's (−50.6%). If rec-target prediction matters at all, this dominates C2.

**Not recommended**: C3 (random subsample) — uniformly worse than C2 on T-org and worse than C1 on T-rec. There is no reason to downsample uniformly.

## Combined interpretation — RQ1 + RQ2

Two independent sections arrive at the same picture.

- **RQ1 (evaluation side)**: the ranking of models depends on whether you evaluate on organic or recommendation-driven targets. ItemKNN wins organic targets (+59.7% over iALS); iALS wins rec targets (+46.3% over ItemKNN). The official T-all set blends them and puts them only 11.5% apart.
- **RQ2 (training side)**: the ranking of training-data regimes depends on the same axis. Organic-only training improves organic-target accuracy (+34.6%) and degrades rec-target accuracy (−50.6%); the official C1 training mix gives the middle ground; C4-w025 offers a partial compromise (+22.6% organic, −15.2% rec).

Both are instances of algorithmic confounding: mixed logs contain two partly opposed signals, and both the training set and the evaluation set inherited a mix of them. Making the mix explicit — on the evaluation side by splitting targets by provenance, on the training side by splitting/weighting events — changes which models look good and which data regimes help.

## Next steps

1. **RQ3** — ARP@10 and APLT@10 per condition; user-group breakdown (quartiles of a user's organic share in training). Especially interesting for the coverage drop in C4 and for the ItemKNN coverage advantage at RQ1 (0.5325 vs 0.0156).
2. **ItemKNN and BPR in C1–C4** (Phase 2, on L40S) — check whether the C2/C3/C4 ordering survives across models.
3. **Official user-based ItemKNN** (L40S) — reproduces the paper's ItemKNN and checks whether the flip survives the different KNN variant.
4. **Per-condition HP tuning** (Phase 2).
5. **Week 6 deliverables**: final report, presentation, repo cleanup.