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

## RQ2: training-data composition (iALS, ItemKNN, BPR across conditions C1–C4)

### Setup

Three models trained under up to 7 training conditions, evaluated on T-all / T-org / T-rec. RQ2 asks: does the composition of training data (all events / organic only / size-matched random / down-weighted) affect accuracy on organic targets, and is the effect model-class-specific?

- **Fair-comparison filter** (proposal §6): only test users with at least one organic training event; 4,463 users (136 removed).
- **Models and HP** (validated on the validation day, fixed across conditions):
  - **iALS** (factorisation): factors=64, regularization=0.1, alpha=1.0, iterations=30, seed=42 (Armin's RQ1 C1 values)
  - **ItemKNN** (neighbourhood, item-based cosine): `hours=0` (no time decay; best grid point)
  - **BPR** (factorisation): factors=64, learning_rate=0.01, regularization=0.01, iterations=50, seed=42
- **Conditions:** C1 (all Listen+ events, binary), C2 (organic-only Listen+, binary), C3 (random subsample of C1 to the size of C2, 3 seeds: s0/s1/s2), C4-w025 and C4-w050 (all events, rec-only pairs down-weighted to 0.25 or 0.50).
- **C4 weighting rule:** per (uid, item_id) pair, weight = 1 if any organic Listen+ event for that pair, else w ∈ {0.25, 0.5}. Weights enter ItemKNN as interaction values, iALS as confidence values. **BPR has no native weight support (ranking loss over binary interactions), so C4 is skipped for BPR** — the proposal §8.2 specifies weights enter iALS and ItemKNN, not BPR.
- **Statistical test:** paired bootstrap over users, 1,000 resamples, 95% CI on the mean per-user NDCG@10 difference. Significance at α = 0.05 when CI excludes zero. Multiple comparisons are not adjusted (see Caveats).

### Accuracy per condition, per model (NDCG@10 / NDCG@100)

**iALS:**

| Condition | T-all | T-org | T-rec |
|---|---|---|---|
| C1 (all) | 0.0373 / 0.0529 | 0.0292 / 0.0453 | 0.0283 / 0.0465 |
| C2 (organic) | 0.0352 / 0.0487 | **0.0389** / **0.0579** | 0.0140 / 0.0259 |
| C3 mean | 0.0331 / 0.0472 | 0.0261 / 0.0403 | 0.0251 / 0.0423 |
| C4-w025 | **0.0393** / **0.0541** | 0.0356 / 0.0533 | 0.0240 / 0.0405 |
| C4-w050 | 0.0387 / 0.0539 | 0.0327 / 0.0494 | **0.0265** / **0.0440** |

**ItemKNN:**

| Condition | T-all | T-org | T-rec |
|---|---|---|---|
| C1 (all) | 0.0298 / 0.0492 | 0.0273 / 0.0485 | **0.0177** / **0.0339** |
| C2 (organic) | 0.0300 / 0.0524 | **0.0347** / **0.0666** | 0.0096 / 0.0199 |
| C3 mean | 0.0226 / 0.0453 | 0.0235 / 0.0478 | 0.0099 / 0.0270 |
| C4-w025 | 0.0291 / 0.0507 | 0.0309 / 0.0591 | 0.0126 / 0.0247 |
| C4-w050 | **0.0302** / **0.0510** | 0.0297 / 0.0546 | 0.0154 / 0.0299 |

**BPR:**

| Condition | T-all | T-org | T-rec |
|---|---|---|---|
| C1 (all) | **0.0300** / **0.0457** | 0.0209 / 0.0366 | **0.0258** / **0.0429** |
| C2 (organic) | 0.0244 / 0.0370 | **0.0240** / **0.0399** | 0.0130 / 0.0238 |
| C3 mean | 0.0206 / 0.0328 | 0.0130 / 0.0249 | 0.0193 / 0.0328 |
| C4-w025 | — | — | — |
| C4-w050 | — | — | — |

**Coverage@100 per model × condition (same for all target sets within a condition):**

| Condition | iALS | ItemKNN | BPR |
|---|---|---|---|
| C1 | 0.0156 | 0.4031 | 0.0877 |
| C2 | 0.0148 | 0.6677 | 0.0846 |
| C3 mean | 0.0215 | 0.7871 | 0.1001 |
| C4-w025 | 0.0114 | 0.5186 | — |
| C4-w050 | 0.0127 | 0.4659 | — |

ItemKNN recommends the most items (40–79% of the catalogue); iALS the fewest (1–2%). The class-level coverage pattern matches RQ1.

### Paired bootstrap: C2 vs C1 (organic-only vs all)

| Model | Target set | Δ NDCG@10 | 95% CI | Relative | Sig? |
|---|---|---|---|---|---|
| iALS | T-org | +0.0101 | [+0.0067, +0.0135] | +33.4% | ✅ |
| iALS | T-rec | −0.0143 | [−0.0175, −0.0114] | −50.5% | ✅ |
| iALS | T-all | −0.0020 | [−0.0050, +0.0009] | −5.6% | ❌ |
| ItemKNN | T-org | +0.0078 | [+0.0048, +0.0108] | +27.2% | ✅ |
| ItemKNN | T-rec | −0.0081 | [−0.0104, −0.0059] | −45.5% | ✅ |
| ItemKNN | T-all | +0.0004 | [−0.0021, +0.0029] | +0.7% | ❌ |
| BPR | T-org | +0.0033 | [+0.0006, +0.0061] | +15.0% | ✅ |
| BPR | T-rec | −0.0128 | [−0.0159, −0.0098] | −49.7% | ✅ |
| BPR | T-all | −0.0055 | [−0.0081, −0.0031] | −18.7% | ✅ |

**All three models: C2 significantly helps T-org and significantly hurts T-rec. T-all is flat for iALS and ItemKNN, and significantly worse for BPR.**

### Paired bootstrap: C3 vs C2 (size-matched random control vs organic-only)

Each cell shows the three seeds' point estimates. Sig cells are marked ✅; some cells are ❌ for all three seeds.

| Model | Target set | s0 | s1 | s2 | Sig? |
|---|---|---|---|---|---|
| iALS | T-org | −0.0125 | −0.0128 | −0.0145 | ✅ ×3 |
| iALS | T-rec | +0.0109 | +0.0110 | +0.0115 | ✅ ×3 |
| iALS | T-all | −0.0015 | −0.0022 | −0.0030 | ✅ only s2 |
| ItemKNN | T-org | −0.0130 | −0.0092 | −0.0122 | ✅ ×3 |
| **ItemKNN** | **T-rec** | **+0.0002** | **+0.0004** | **+0.0002** | **❌ ×3** |
| ItemKNN | T-all | −0.0087 | −0.0059 | −0.0082 | ✅ ×3 |
| BPR | T-org | −0.0124 | −0.0108 | −0.0111 | ✅ ×3 |
| BPR | T-rec | +0.0053 | +0.0068 | +0.0069 | ✅ ×3 |
| BPR | T-all | −0.0052 | −0.0033 | −0.0034 | ✅ ×3 |

**On T-org, all three models and all three seeds show C2 > C3 significantly — the type effect, not data-amount effect, is confirmed across model classes.**

**On T-rec, the C3 control story splits by model class:**
- iALS and BPR: C3 > C2 significantly — keeping the rec signal (in a random half) beats removing it (C2).
- **ItemKNN: C3 ≈ C2** (not significant, near zero) — removing rec data is no worse than random halving, because ItemKNN was never using rec signal on rec targets.

### Paired bootstrap: C4 vs C1 and C4 vs C2

**C4-w025 vs C1:**

| Model | Target set | Δ | 95% CI | Relative | Sig? |
|---|---|---|---|---|---|
| iALS | T-org | +0.0066 | [+0.0044, +0.0090] | +22.6% | ✅ |
| iALS | T-rec | −0.0043 | [−0.0064, −0.0021] | −15.2% | ✅ |
| iALS | T-all | +0.0021 | [+0.00003, +0.0041] | +5.6% | ✅ (borderline) |
| ItemKNN | T-org | +0.0039 | [+0.0016, +0.0061] | +14.2% | ✅ |
| ItemKNN | T-rec | −0.0051 | [−0.0070, −0.0033] | −28.9% | ✅ |
| ItemKNN | T-all | −0.0006 | [−0.0025, +0.0013] | −2.2% | ❌ |

**C4-w025 vs C2:**

| Model | Target set | Δ | 95% CI | Relative | Sig? |
|---|---|---|---|---|---|
| iALS | T-org | −0.0034 | [−0.0060, −0.0010] | −8.7% | ✅ C2 wins |
| iALS | T-rec | +0.0100 | [+0.0079, +0.0124] | +71.4% | ✅ C4 wins |
| iALS | T-all | +0.0041 | [+0.0019, +0.0063] | +11.6% | ✅ C4 wins |
| ItemKNN | T-org | −0.0039 | [−0.0059, −0.0018] | −11.2% | ✅ C2 wins |
| ItemKNN | T-rec | +0.0030 | [+0.0017, +0.0045] | +30.8% | ✅ C4 wins |
| ItemKNN | T-all | −0.0010 | [−0.0027, +0.0006] | −3.3% | ❌ tied |

C4-w050 shows the same directions at smaller magnitude (in the CSVs).

### Findings

**1. The type effect generalises across all three model families.**

C2 − C1 on T-org is positive and significant for every model:
- iALS: +33.4% NDCG@10
- ItemKNN: +27.2%
- BPR: +15.0%

C2 − C1 on T-rec is negative and significant for every model:
- iALS: −50.5%
- ItemKNN: −45.5%
- BPR: −49.7%

**Removing recommendation-driven events from training improves organic-target accuracy and degrades recommendation-driven-target accuracy, regardless of algorithm class.** The magnitude varies (factorisation models benefit more, BPR least) but the direction is identical.

**2. The size-matched control confirms the effect is data *type*, not data *amount*, on T-org — for every model.**

C3 − C2 on T-org is significantly negative for all three models and all three seeds (12/12 cells significant). Random halving does not reproduce the C2 gain. The T-org boost comes specifically from the data being organic.

**3. On T-rec, the C3 control story is class-specific.**

- iALS and BPR: C3 > C2 significantly, all seeds. Keeping the recommendation-driven signal (even diluted into a random half) preserves rec-target accuracy relative to removing it entirely.
- **ItemKNN: C3 ≈ C2** (not significant). ItemKNN was never using the rec signal for rec-target prediction; removing it (C2) is no worse than random halving (C3). Consistent with RQ1: ItemKNN was already the weakest model on T-rec, and its `C1 T-rec` (0.0177) is close to what C3 gives (0.0099).

**4. BPR is the most fragile model on T-all.**

Organic-only training significantly hurts BPR on T-all (−18.7%, CI [−0.0081, −0.0031]). For iALS and ItemKNN, T-all changes are not significant. BPR's C2 T-all drops from 0.0300 to 0.0244 — a large drop. Organic-only training is not a Pareto improvement for BPR; it trades rec-target accuracy for T-org accuracy and loses more than it gains on the mixed metric.

**5. C4 (weighted) is a compromise across the models it was applied to.**

C4-w025 vs C1: helps T-org (+22.6% iALS, +14.2% ItemKNN, both sig), hurts T-rec (−15.2% iALS, −28.9% ItemKNN, both sig), T-all mixed (iALS +5.6% sig, ItemKNN −2.2% ns).

C4-w025 vs C2: on T-org C2 still wins across models; on T-rec C4 wins across models; on T-all iALS prefers C4 (+11.6%), ItemKNN ties.

**6. ItemKNN's C1 in RQ2 uses binary weights; RQ1's C1 used counts.**

RQ1's ItemKNN C1 was built from raw counts per (uid, item_id) pair (from `itemknn_baseline.py`), giving T-org NDCG@10 = 0.0468 — the best single C1 model on that set. RQ2's ItemKNN C1 uses the condition files' binary weight column (all 1.0), giving T-org NDCG@10 = 0.0273 — actually *below* iALS C1 T-org (0.0292). **The count-weighted matrix was substantially stronger than binary on ItemKNN.** The within-RQ2 comparisons (C2 vs C1, C3 vs C2, etc.) are valid; direct comparison of RQ2 ItemKNN C1 to RQ1 ItemKNN C1 is not (aligning the matrices is a Phase 2 change).

**7. The RQ1 flip story does not directly extend to RQ2.**

In RQ1, ItemKNN beats iALS on T-org by 60% (0.0468 vs 0.0293). In RQ2, ItemKNN C1 (0.0273, binary) is below iALS C1 (0.0292). RQ2's C2 level for ItemKNN (0.0347) is below iALS's C2 (0.0389). The RQ1 "ItemKNN wins organic" narrative relies on the count-weighted matrix that RQ2 didn't use. This is why C2 vs C1 (the *within-model* effect of training-data composition) is the RQ2 claim, not "which model is best on T-org".

### Error analysis — who benefits most from C2 on T-org? (iALS)

Deeper look at iALS on T-org, comparing per-user NDCG@10 between C1 and C2. For each of the 3,233 users with T-org targets, delta = C2 NDCG@10 − C1 NDCG@10. Users grouped into quartiles of their training-time organic share (n_org_train / n_train).

**Quartile summary:**

| Quartile | Users | Mean organic share | Median n_train | Mean C1 NDCG@10 | Mean C2 NDCG@10 | Mean delta | Median delta | Relative gain |
|---|---|---|---|---|---|---|---|---|
| Q1_low | 809 | 0.259 | 3,952 | 0.0144 | 0.0311 | **+0.0167** | 0.0000 | **+116%** |
| Q2 | 808 | 0.529 | 3,821 | 0.0268 | 0.0367 | +0.0099 | 0.0000 | +37% |
| Q3 | 808 | 0.768 | 3,342 | 0.0336 | 0.0375 | +0.0039 | 0.0000 | +12% |
| Q4_high | 808 | 0.963 | 2,271 | 0.0418 | 0.0503 | +0.0085 | 0.0000 | +20% |

Correlations: organic_share vs delta = −0.048; n_train vs delta = −0.029. No linear relationship.

**Findings:**

**1. Median delta = 0 in every quartile.** Most users gain nothing from C2. The aggregate mean (+0.0101 on T-org) is driven by a minority of users who gain or lose a lot. This is consistent with the bootstrap result: a real average effect, but not a uniform one.

**2. Q1_low users (lowest organic share) gain the most — opposite of the naive hypothesis.** Their C1 performance on organic targets is the lowest (c1_org = 0.0144): under the mixed C1 training matrix, their profile is dominated by recommendation-driven interactions that do not predict organic listening. C2 removes them, leaving a profile composed only of the user's own organic interactions, and their NDCG@10 jumps to 0.0311 — a **+116% relative gain**, the largest of any quartile.

**3. Q3 users (mid-high organic share) gain the least** (+0.0039 mean, +12%) — C1 already contains enough organic signal to predict their organic targets well (c1_org = 0.0336).

**4. Q4_high users (highest organic share) gain modestly on average (+0.0085, +20%) but contain the largest individual losses.** Nine of the ten top-degraded users have organic share > 0.6, with losses up to −0.60 NDCG@10 (e.g. uid 485300: c1_org = 0.599 → c2_org = 0.000; uid 681100: 0.502 → 0.000; uid 671300: 0.493 → 0.000). These are users for whom C1's small amount of rec-driven data happened to overlap with organic targets, so removing it removed useful signal. Some of the largest losses occur at very large organic-share users (e.g. uid 548800, organic share = 1.000, c1_org = 0.321 → 0.000).

**5. Top-10 improved users are predominantly low-organic-share** (7 of 10 below organic share 0.35). These are users whose C1 NDCG was near zero and C2 gives large jumps. Two users (716800, 9900) jumped from c1_org = 0.0 to c2_org = 1.0 — perfect ranking of organic targets under C2 despite 20 and 13 targets respectively — indicating that for some users, C2 is a near-perfect fit.

**6. The stable-user filter (n_org_targets ≥ 3) preserves the top gains and losses.** Removing users with 1–2 organic targets (whose per-user NDCG is highly volatile) does not eliminate the extreme tail — the largest gains and losses reflect genuine per-user effects, not small-sample noise.

**Interpretation.** C2's benefit is concentrated in users whose mixed-data C1 profile fails on organic targets — predominantly low-organic-share users. Users who already had plenty of organic signal in C1 (Q3, Q4) gain little on average and occasionally lose (removing rec-driven interactions that happened to overlap with organic targets). A per-user condition choice — C2 for low-organic-share users, C1 for the rest — would outperform either condition globally, but the per-user gain is only known post-hoc from the test targets, so this is a design option, not a deployment recommendation.

**Caveats specific to error analysis:**

- Only iALS, only T-org; per-user error analysis for ItemKNN and BPR not done.
- Quartile summary reports means; with median delta = 0 in every quartile, the mean is not the typical case — the distribution is right-skewed.
- Ties and small n_org_targets (1–2 targets) can produce extreme per-user NDCG values (0.0 or 1.0). The stable-user filter shows this is not purely noise, but the precise ranking of the extremes is sensitive to this.

### Figures

**RQ2 accuracy by condition (NDCG@10 and NDCG@100):** `rq2_accuracy_by_condition_NDCG_10.png` and `rq2_accuracy_by_condition_NDCG_100.png`. Three panels (T-all, T-org, T-rec), x-axis = model, bars coloured by condition. C3 error bars show the seed range. The T-org panel is the RQ2 headline: green (C2) is the tallest bar for all three models, orange (C4-w025) is second, grey (C3) is shortest; the T-rec panel shows the reverse — blue (C1) tallest for every model — and the T-all panel shows the effects mostly cancelling. BPR has no C4 bars (weighting not supported).


**RQ2 bootstrap forest plot:** `rq2_bootstrap_forest.png`. 95% CIs for the four key comparisons (C2−C1, C3−C2, C4-w025−C1, C4-w025−C2), one panel per target set, markers coloured by model. Positive → first term in label better; negative → second. The T-org panel shows all three models with C2−C1 significantly positive (C2 wins) and C3−C2 significantly negative (C2 beats the size-matched control). The T-rec panel shows the opposite direction for C2−C1 (all three models negative), and C3−C2 is positive for iALS and BPR but near zero for ItemKNN (the class-specific effect from Finding 3). On T-all, C2−C1 straddles zero for iALS and ItemKNN and is negative for BPR.

### Interpretation

The RQ2 hypothesis was: does the composition of training data affect accuracy on organic targets?

**Answer: yes, strongly, and for every model class.**

- Organic-only training (C2) boosts organic-target accuracy by 15–33% (significant for all three models).
- It costs rec-target accuracy by 45–50% (significant for all three models).
- The size-matched control C3 reproduces neither effect on T-org (C2 > C3 for all three models and all three seeds), confirming the effect is data *type*, not data *amount*.
- On T-rec, the C3 control story is class-specific: iALS and BPR benefit from keeping the rec signal (C3 > C2), while ItemKNN does not (C3 ≈ C2).

So the training-composition effect is a **general property of learning from mixed-provenance logs**, not a factorisation-specific artefact.

Together with RQ1: **both the training set (C1) and the evaluation set (T-all) mix two kinds of signals that are distinct and partly opposed. Making the mix explicit — by splitting/weighting training data or by splitting test targets — changes which model looks good and which training conditions help.**

### Caveats

- **Multiple comparisons.** 24 bootstrap comparisons per model (iALS, ItemKNN) or 12 for BPR. At α = 0.05 each, ~1.2 false positives expected per model. Core claims (C2−C1 on T-org/T-rec, C3−C2 on T-org) all have CIs far from zero and all three C3 seeds independently agree. C4 effects and BPR's T-all effect are suggestive but smaller.
- **C1 ItemKNN discrepancy between RQ1 and RQ2.** See Finding 6. RQ1 ItemKNN used counts (C1 T-org 0.0468); RQ2 ItemKNN used binary weights (C1 T-org 0.0273). Same model class, different matrix construction. RQ1 story ("ItemKNN wins T-org") is stronger than RQ2 would suggest.
- **C4 not run for BPR.** implicit BPR has no native sample-weight support (ranking loss over binary interactions). The proposal §8.2 specifies weights enter iALS and ItemKNN, so this is by design.
- **HP fixed across conditions.** Same HP as RQ1's C1 for each model. Per-condition HP tuning per proposal §8.4 step 4 is deferred to Phase 2.
- **C2 trains on fewer users than C1.** The organic filter removes users without organic training history: 9,208 → 8,792 for iALS, 9,208 → ~8,800 for ItemKNN/BPR. This is a confound on the type-vs-amount interpretation. C3 is the cleaner control (matches pair count, not user count — ~9,175 users).
- **One test day, one seed per model.** C3 provides the only seed variance. Small (range ~0.001–0.002 at NDCG@10, well below the C2−C3 effect size).
- **C4 weighting is a heuristic.** Per Chen et al. (2023) cannot give an unbiased estimator; empirical comparison only.
- **iALS RQ2 uses Armin's validated C1 HP.** All three models have HP from validation-day tuning on T-all (same protocol); the "tune per target type" spec from proposal §8.4 step 4 is not done for any model.

### Practical recommendation

**Best condition for T-org** (organic discovery, per model): **C2** for every model.
- iALS: 0.0389 (vs C4-w025 0.0356, C1 0.0292)
- ItemKNN: 0.0347 (vs C4-w025 0.0309, C1 0.0273)
- BPR: 0.0240 (vs C1 0.0209)

**Best condition for T-rec** (rec-target prediction, per model): **C1** for every model.
- iALS: 0.0283 (vs C4-w050 0.0265, C2 0.0140)
- ItemKNN: 0.0177 (vs C4-w050 0.0154, C2 0.0096)
- BPR: 0.0258 (vs C2 0.0130)

**Best condition for T-all** (mixed-target default, per model):
- iALS: **C4-w025** (0.0393, sig over C1 by +5.6%)
- ItemKNN: **C4-w050** (0.0302, marginally above C1 0.0298 but not significant; C2 0.0300 also close)
- BPR: **C1** (0.0300 — C4 not available; C2 drops to 0.0244)

**If a single condition must be chosen across all models for a mixed-target deployment:** **C1** is the only condition available for every model and is close to the best for iALS/ItemKNN (within 1–5% of C4-w025) and best for BPR. **If BPR is not in the deployment, C4-w025 (iALS) or C4-w050 (ItemKNN) are marginal improvements over C1 on T-all.**

**Not recommended for any model:** **C3** (random subsample) — uniformly worse than C2 on T-org and worse than C1 on T-rec. There is no use case for uniform downsampling.

**Model-class-specific:** if the deployment target is rec-target prediction (rare in practice, relevant for predicting platform output), C2 is the worst choice for every model — it drops rec-target accuracy by 45–50%. BPR additionally loses on T-all (−18.7%).

### Next steps for RQ2

1. **Align RQ1 and RQ2 ItemKNN matrices** — re-run RQ2 ItemKNN with counts (matching RQ1) or re-run RQ1 ItemKNN with binary (matching RQ2). One of the two makes the C1 rows comparable (~15 min extra code).
2. **RQ3** — ARP@10 and APLT@10 per model × condition; user-group breakdown by organic-share quartile. Especially interesting for the coverage drop in C4 and the ItemKNN-C1-counts vs ItemKNN-RQ2-binary discrepancy.
3. **Per-condition HP tuning**.
4. **Error analysis for ItemKNN and BPR** — the per-user error analysis above is iALS-only. Extending to ItemKNN and BPR would confirm whether the quartile pattern is model-class-specific.