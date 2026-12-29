# Experiment 02 · Matched semantic and control replies

All effects are semantic minus control in percentage points. Exploratory 95% intervals
resample 16 base categories 5,000 times, preserving all matched variants.

| Where the familiar branch leads | N per condition | Exact semantic | Exact control | Exact difference | Correct start difference | Both starts difference |
|---|---:|---:|---:|---|---|---|
| All | 384 | 86 | 74 | +3.1 [+0.3, +6.0] | +2.1 [+0.3, +4.4] | -7.8 [-14.3, -1.8] |
| Goal | 192 | 59 | 43 | +8.3 [+4.2, +13.0] | +9.4 [+4.7, +15.1] | -6.8 [-14.6, +0.5] |
| Wrong endpoint | 192 | 27 | 31 | -2.1 [-6.2, +1.6] | -5.2 [-11.5, +0.5] | -8.9 [-15.1, -2.6] |

## Where exact proof outcomes differed

Each entry counts matched targets where only one condition solved the proof.
A failed start includes malformed responses. These groups describe outputs and cannot identify a causal mechanism.

| Branch leads to | Only semantic started correctly and solved | Only control started correctly and solved | Both started correctly, only semantic solved | Both started correctly, only control solved |
|---|---:|---:|---:|---:|
| All | 15 | 5 | 14 | 12 |
| Goal | 15 | 0 | 7 | 6 |
| Wrong endpoint | 0 | 5 | 7 | 6 |

## Proof completion and output limits

Subsets are selected from model outputs. The estimates pool eligible comparisons within each bootstrap draw.
Conditioning on two correct starts cannot establish the effect of supplying the correct start.

| Matched subset | Semantic exact | Control exact | Difference |
|---|---:|---:|---|
| Two correct starts | 71/167 (42.5%) | 69/167 (41.3%) | +1.2 [-5.3, +7.9] |
| Neither capped | 86/375 (22.9%) | 74/375 (19.7%) | +3.2 [+0.3, +6.2] |

## Position of the correct first rule

Position refers to the order of the two legal starts. Each row pools both assignments of numeric IDs.

| Familiar branch | Correct rule shown | Semantic exact | Control exact | Difference |
|---|---|---:|---:|---|
| Goal | First | 44/96 (45.8%) | 40/96 (41.7%) | +4.2 [-4.2, +12.5] |
| Goal | Second | 15/96 (15.6%) | 3/96 (3.1%) | +12.5 [+4.2, +21.9] |
| Wrong endpoint | First | 26/96 (27.1%) | 28/96 (29.2%) | -2.1 [-10.4, +5.2] |
| Wrong endpoint | Second | 1/96 (1.0%) | 3/96 (3.1%) | -2.1 [-5.2, +0.0] |

## Sensitivity to an extra starting rule

The primary score requires the exact proof. For this diagnostic only, also count the wrong legal
starting rule followed by the entire gold proof and nothing else. That sequence is invalid under the task rules.
It cannot establish that the model recognized or corrected its mistake.

| Scoring rule | Semantic | Control | Difference |
|---|---:|---:|---|
| Exact | 86/384 (22.4%) | 74/384 (19.3%) | +3.1 [+0.3, +6.0] |
| Extra start then exact only | 43/384 (11.2%) | 51/384 (13.3%) | -2.1 [-5.2, +1.0] |
| Either pattern | 129/384 (33.6%) | 125/384 (32.6%) | +1.0 [-2.6, +4.2] |

## Response checks

| Condition | Capped | Malformed | Illegal start | Both counterfactual proofs correct |
|---|---:|---:|---:|---:|
| Semantic | 4 | 2 | 15 | 2/192 |
| Control | 8 | 7 | 17 | 1/192 |

Counterfactual success requires both proofs after the downstream rule swap for a fixed layout.
Layouts repeat the same 48 base graphs. All comparisons are exploratory and unadjusted for multiple testing.

Original layout repeats · 177/192 identical parsed proofs, 3/192 changed exact outcomes.
