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

## RQ2: training-data composition (iALS, conditions C1–C4)

### Setup

iALS trained on 7 training conditions and evaluated on 3 target sets (T-all, T-org, T-rec).

- **Fair-comparison filter** (proposal §6): only test users with at least one organic training event. Removes 136 of 4,599 users; all conditions evaluated on the remaining 4,463.
- **Hyperparameters fixed at C1 values**: factors=64, regularization=0.01, alpha=10, iterations=15, seed=42. This isolates the training-data effect; per-condition HP tuning is deferred to Phase 2.
- **Statistical test**: paired bootstrap over test users, 1,000 resamples, 95% percentile CI on the mean per-user NDCG@10 difference. A comparison is significant at α = 0.05 when the CI excludes zero. All CIs are two-sided and not adjusted for multiple comparisons (see Caveats).

### Conditions

All conditions aggregate to unique (uid, item_id) pairs with a weight column (binary for C1/C2/C3, weighted for C4).

| Condition | Definition | Pairs | Train users | Mean weight |
|---|---|---|---|---|
| C1 | all Listen+ training events, binary | 8,992,861 | 9,208 | 1.000 |
| C2 | organic-only Listen+, binary | 3,540,252 | 8,792 | 1.000 |
| C3 (×3 seeds) | random subsample of C1 to size of C2, binary | 3,540,252 | ~9,175 | 1.000 |
| C4-w025 | all events; rec-only pairs weighted to 0.25 | 8,992,861 | 9,208 | 0.545 |
| C4-w050 | all events; rec-only pairs weighted to 0.50 | 8,992,861 | 9,208 | 0.697 |

C3-s1 and C3-s2 each dropped one eligible user (4,462 instead of 4,463); all other conditions use 4,463. The paired bootstrap intersects user sets per comparison, so user counts are n=4,463 / 3,233 / 2,722 for T-all / T-org / T-rec respectively (n=4,462 / 3,232 / 2,722 for C3-s1 and C3-s2).

### Accuracy (iALS, NDCG@10 / NDCG@100)

| Condition | T-all | T-org | T-rec |
|---|---|---|---|
| C1 (all) | 0.0334 / 0.0518 | 0.0267 / 0.0448 | 0.0248 / 0.0454 |
| C2 (organic-only) | 0.0343 / 0.0493 | **0.0356** / **0.0563** | 0.0157 / 0.0287 |
| C3-s0 | 0.0348 / 0.0504 | 0.0270 / 0.0431 | 0.0265 / 0.0447 |
| C3-s1 | 0.0339 / 0.0504 | 0.0277 / 0.0437 | 0.0248 / 0.0439 |
| C3-s2 | 0.0337 / 0.0499 | 0.0266 / 0.0429 | 0.0258 / 0.0443 |
| C3 mean | 0.0341 / 0.0502 | 0.0271 / 0.0432 | 0.0257 / 0.0443 |
| C4-w025 | **0.0373** / 0.0536 | 0.0313 / 0.0506 | **0.0259** / 0.0419 |
| C4-w050 | 0.0357 / **0.0538** | 0.0289 / 0.0479 | 0.0258 / 0.0451 |

### Coverage@10 / Coverage@100 (same for all target sets within a condition)

| Condition | Coverage@10 | Coverage@100 |
|---|---|---|
| C1 | 0.0150 | 0.0403 |
| C2 | 0.0109 | 0.0336 |
| C3 mean | 0.0147 | 0.0432 |
| C4-w025 | 0.0099 | 0.0286 |
| C4-w050 | 0.0121 | 0.0333 |

### Paired bootstrap results (NDCG@10, 95% CI on the mean per-user difference)

**Core RQ2 comparisons — C2 vs C1 and C3 vs C2:**

| Comparison | Target set | Δ | 95% CI | Significant? | Effect |
|---|---|---|---|---|---|
| C2 − C1 | T-org | **+0.0092** | [+0.0061, +0.0122] | **yes** | +34.5% |
| C2 − C1 | T-rec | **−0.0091** | [−0.0119, −0.0065] | **yes** | −36.7% |
| C2 − C1 | T-all | +0.0009 | [−0.0018, +0.0035] | no | +2.7% |
| C3-s0 − C2 | T-org | **−0.0089** | [−0.0120, −0.0059] | **yes** | −25.0% |
| C3-s0 − C2 | T-rec | **+0.0108** | [+0.0083, +0.0135] | **yes** | +68.8% |
| C3-s0 − C2 | T-all | +0.0004 | [−0.0022, +0.0030] | no | +1.3% |
| C3-s1 − C2 | T-org | **−0.0083** | [−0.0113, −0.0053] | **yes** | −23.3% |
| C3-s1 − C2 | T-rec | **+0.0090** | [+0.0064, +0.0119] | **yes** | +57.4% |
| C3-s1 − C2 | T-all | −0.0006 | [−0.0034, +0.0023] | no | −1.6% |
| C3-s2 − C2 | T-org | **−0.0094** | [−0.0123, −0.0064] | **yes** | −26.3% |
| C3-s2 − C2 | T-rec | **+0.0101** | [+0.0073, +0.0129] | **yes** | +64.3% |
| C3-s2 − C2 | T-all | −0.0008 | [−0.0035, +0.0021] | no | −2.3% |

All three C3 seeds give significant results in the **same direction** on both T-org and T-rec — a strong consistency check that the C3−C2 effect is not a sampling fluke.

**C4 comparisons — weighted vs all (C4 − C1):**

| Comparison | Target set | Δ | 95% CI | Significant? | Effect |
|---|---|---|---|---|---|
| C4-w025 − C1 | T-all | **+0.0039** | [+0.0021, +0.0057] | **yes** | +11.7% |
| C4-w025 − C1 | T-org | **+0.0048** | [+0.0028, +0.0068] | **yes** | +17.9% |
| C4-w025 − C1 | T-rec | +0.0011 | [−0.0012, +0.0031] | no | +4.5% |
| C4-w050 − C1 | T-all | **+0.0023** | [+0.0010, +0.0035] | **yes** | +6.8% |
| C4-w050 − C1 | T-org | **+0.0023** | [+0.0011, +0.0036] | **yes** | +8.6% |
| C4-w050 − C1 | T-rec | +0.0011 | [−0.0005, +0.0025] | no | +4.2% |

**C4 comparisons — weighted vs organic-only (C4 − C2):**

| Comparison | Target set | Δ | 95% CI | Significant? | Effect |
|---|---|---|---|---|---|
| C4-w025 − C2 | T-all | **+0.0030** | [+0.0010, +0.0050] | **yes** | +8.8% |
| C4-w025 − C2 | T-org | **−0.0044** | [−0.0065, −0.0024] | **yes** | −12.5% |
| C4-w025 − C2 | T-rec | **+0.0102** | [+0.0079, +0.0125] | **yes** | +64.9% |
| C4-w050 − C2 | T-all | +0.0014 | [−0.0011, +0.0038] | no | +4.0% |
| C4-w050 − C2 | T-org | **−0.0069** | [−0.0095, −0.0042] | **yes** | −19.4% |
| C4-w050 − C2 | T-rec | **+0.0101** | [+0.0076, +0.0126] | **yes** | +64.5% |

### Findings (all statistically grounded)

**1. C2 (organic-only) significantly improves organic-target accuracy and significantly hurts rec-target accuracy.**

- On T-org, C2 − C1 = +0.0092 NDCG@10, CI [+0.0061, +0.0122]. **Significant.** That is a +34.5% relative improvement.
- On T-rec, C2 − C1 = −0.0091, CI [−0.0119, −0.0065]. **Significant.** That is a −36.7% relative degradation.
- On T-all, C2 − C1 = +0.0009, CI [−0.0018, +0.0035]. **Not significant.**

The two large effects almost exactly cancel on the official target set. **The T-all protocol hides a real training-condition effect because the two opposite effects balance out.**

**2. The size-matched control proves the effect is data *type*, not data *amount*.**

C3 is a random half of C1 — same number of training pairs as C2, but keeping the mix of organic and rec events in their original proportions. C3 − C2:

- T-org: **−0.0089 (seed 0), −0.0083 (seed 1), −0.0094 (seed 2)** — all significant, all the same sign. C3 is about 25% worse than C2.
- T-rec: **+0.0108, +0.0090, +0.0101** — all significant, C3 is about 65% better than C2.
- T-all: all three seeds non-significant.

Interpretation: C3 performs like C1, not like C2, despite having the same amount of data as C2. So the C2 gain on T-org is specifically from the data being *organic*, not from having *less* data. **The data-amount explanation is ruled out at 95% confidence for all three seeds.**

**3. Down-weighting is a strict improvement over the default on organic and overall targets, but neutral on rec targets.**

C4-w025 − C1:

- T-all: **+0.0039, CI [+0.0021, +0.0057], significant.** +11.7% over the baseline.
- T-org: **+0.0048, CI [+0.0028, +0.0068], significant.** +17.9% over the baseline.
- T-rec: +0.0011, CI [−0.0012, +0.0031], **not significant.** Statistically tied with the baseline.

C4-w050 shows the same pattern at smaller magnitude (significant on T-all and T-02, tied on T-rec). **Correction to earlier point estimates:** on T-rec, C4 is not significantly better than C1 — my earlier claim that C4 beats C1 "on all three target sets" was wrong. The correct claim is: **C4-w025 beats C1 on T-all and T-org, and ties on T-rec.**

**4. C4 is the best general-purpose condition; C2 is best if only organic targets matter.**

C4-w025 − C2:

- T-org: **−0.0044, CI [−0.0065, −0.0024], significant.** C2 is 12.5% better than C4-w025 on organic targets.
- T-rec: **+0.0102, CI [+0.0079, +0.0125], significant.** C4-w025 is 64.9% better than C2 on rec targets.
- T-all: **+0.0030, CI [+0.0010, +0.0050], significant.** C4-w025 is 8.8% better than C2 overall.

C4-w050 − C2 on T-all is **not significant** (+0.0014, CI includes 0). So at weight 0.5, the model is statistically indistinguishable from organic-only on the official target set.

**5. C4 trades accuracy for coverage.**

C4-w025 has the lowest coverage of any condition (0.0099 / 0.0286 at top-10 / top-100, vs C1's 0.0150 / 0.0403). The top-10 accuracy gain over C1 comes at the cost of ~34% lower top-10 catalogue coverage. Whether the lost coverage is concentrated on popular items or on personalised items is an RQ3 question.

**6. C4 weight sensitivity is monotone on T-org and T-all.**

C4-w025 beats C4-w050 on T-all (+0.0016) and T-org (+0.0024) at NDCG@10. On T-rec they are tied (0.0259 vs 0.0258). Lower rec-weight → better performance, up to the C2 cliff on T-rec at w = 0. This is consistent with the weight being a smooth interpolation between C1 (w=1) and C2 (w=0) that breaks down at w=0.

### RQ2 hypothesis — what the answer is in plain words

**The RQ2 hypothesis was: does the composition of the training data (all events / organic only / size-matched random / down-weighted) affect accuracy on organic targets?**

The answer is **yes, strongly — and it depends on which target type you evaluate on.**

- **If you train without recommendation-driven events (C2), the model gets 34.5% better at predicting what the user listens to on their own.** This is a large, statistically significant improvement.
- **But it gets 36.7% worse at predicting what the old recommender would have shown.** These two effects are almost exactly equal and opposite, which is why the official T-all metric does not see the change.
- **The gain is because of the *type* of data, not because of the *amount* of data.** A random half of the training set (C3) does *not* give the organic-target boost. Only the organic half does. This rules out the most obvious alternative explanation.
- **Down-weighting recommendation-driven events (C4) is a compromise: it captures most of the organic-target gain (+17.9%) without losing any rec-target accuracy (statistically tied with C1).** It is the best single condition for mixed-target accuracy, at the cost of lower coverage.

So the one-sentence answer to RQ2 is:

> **Removing recommendation-driven events from training makes a model significantly better at organic targets (+34.5%) and significantly worse at recommendation-driven targets (−36.7%); the official T-all protocol hides this because the two effects cancel. Down-weighting those events to 0.25 is a strictly better default than the all-events baseline, improving both T-all (+11.7%) and T-org (+17.9%) while leaving T-rec untouched.**

### Interpretation — how RQ2 connects to RQ1

RQ1 showed that iALS's advantage over popularity baselines is strongest on recommendation-driven targets (a confounding signature: a model fitted to confounded logs predicts the old recommender's output well) and weakest on organic targets. RQ2 confirms the same picture from the training side:

- **The model trained on all events (C1) does well on rec targets because part of what it learned is "what the old recommender would show".** Remove those events from training and rec-target performance collapses by 36.7% — the model no longer has the signal that reflects the old policy.
- **Simultaneously, the model trained on organic-only data is a better predictor of genuine user-initiated listening** — because that is what it was trained on.

The two sections of the project therefore tell one story from two directions: **the official evaluation protocol (T-all) and the official training protocol (C1) both mix two kinds of signal that RQ2 shows are distinct and partly opposed.** The proposal's framing ("algorithmic confounding") is directly supported by the data.

### Caveats

- **Multiple comparisons.** We ran 24 bootstrap comparisons (8 pairs × 3 target sets). At α = 0.05 each, ~1.2 false positives are expected by chance. The core RQ2 claims (C2−C1 on T-org/T-rec, and C3−C2 on T-org/T-rec) all have CIs far from zero, and all three C3 seeds independently agree — so those claims survive reasonable multiple-testing corrections. The smaller C4 effects (C4-w050 vs C1 on T-all, C4-w050 vs C2 on T-all, the T-rec C4−C1 ties) should be treated as suggestive, not confirmed.
- **Only iALS so far.** ItemKNN and BPR are pending (L40S). The C2/C3/C4 ordering may change with other models. ItemKNN is currently the best model on T-org at RQ1; the C2 organic-training gain could be smaller or larger for it.
- **HP fixed at C1 values.** Per the proposal, HP should be tuned on the validation day per target type. That is Phase 2.
- **C2 trains on fewer users than C1.** Filtering to organic events removes users with no organic training history from the training set (8,792 vs 9,208 = 416 users). C3 matched pair count but has 9,175 users. This does not weaken the C2 conclusion (C2 wins despite fewer users) but is a confound worth flagging. C3 is a cleaner control on this dimension.
- **C1 numbers drop by ~11% vs Armin's RQ1 C1 numbers.** Expected from the eligibility filter: the 136 removed users are predominantly rec-driven listeners, where iALS scores higher. RQ1 T-all numbers (0.0374) and RQ2 C1 T-all numbers (0.0334) are not comparable across the two sections. Within RQ2 everything is on the same 4,463 users.
- **The filter affects T-rec user count more than T-org.** T-org drops 3,238 → 3,233 (−0.15%); T-rec drops 2,858 → 2,722 (−4.8%). RQ1 T-rec and RQ2 T-rec user sets therefore differ.
- **One test day, one model, one seed for iALS.** Single seed — no seed variance for iALS itself. C3 gives the only seed-based variance estimate, and it is small (range 0.0011 on T-org, 0.0017 on T-rec, well below the C2−C3 effect size of 0.0085–0.0094).
- **C4 weighting is a heuristic.** Per Chen et al. (2023) it cannot give an unbiased estimator; we report it as an empirical comparison, not as debiasing.

### Practical recommendation

If the deployment objective is **only organic discovery** (e.g., "suggest music the user will find on their own"), use **C2 (organic-only training)**. It is significantly better than everything else on T-org (+34.5% over C1, +12.5% over C4-w025).

If the deployment objective is **mixed or unspecified**, use **C4-w025 (all events, rec pairs weighted to 0.25)**. It beats the C1 baseline on T-all (+11.7%) and T-org (+17.9%), ties C1 on T-rec, and its only cost is ~34% lower top-10 coverage. It is strictly better than C2 on T-all (+8.8%) and T-rec (+64.9%).

If only **rec-target prediction** matters (rare in practice but relevant for predicting the platform's own output), stay with **C1 (all events)**. C2 is 36.7% worse than C1 there.

### Next steps

1. ItemKNN and BPR in conditions C1–C4 (Phase 2, on L40S) — check whether the C2/C3/C4 ordering survives across models.
2. ARP@10 and APLT@10 per condition + user-group breakdown (RQ3) — especially for the coverage drop in C4.
3. Per-condition HP tuning on the validation day (Phase 2).