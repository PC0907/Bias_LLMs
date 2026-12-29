# Experiment 01 · Which rule comes first?

Qwen3.5-4B produced a correct zero-shot proof on **45 of 96** targets when the correct starting rule appeared before its competitor, and **2 of 96** when it appeared later. In this pilot the earlier rule always had the lower number. We need to separate those two cues before interpreting a preference for a familiar association.

## What changed with eight demonstrations?

Each of 192 targets was presented once without examples and once under each of three histories. The familiar branch worked in 2, 4 or 6 of the eight examples. The table pools those three histories. Smoke replies overlap the pilot and are excluded.

| Measure | No examples | Eight examples |
|---|---:|---:|
| Exact proof | 47/192 (24.5%) | 38/576 (6.6%) |
| Four-step exact proof | 23/96 (24.0%) | 26/288 (9.0%) |
| Six-step exact proof | 24/96 (25.0%) | 12/288 (4.2%) |
| Correct first rule | 97/192 (50.5%) | 288/576 (50.0%) |
| Exact proof among correct starts | 47/97 (48.5%) | 38/288 (13.2%) |
| Earlier legal rule chosen | 186/192 (96.9%) | 515/576 (89.4%) |
| Both competing starts in first two slots | 59/192 (30.7%) | 290/576 (50.3%) |
| Same first rule after the downstream swap | 94/96 pairs | 285/288 pairs |
| Both counterfactual proofs correct | 0/96 pairs | 0/288 pairs |

A downstream swap reverses the correct first rule. The same-rule count requires two parsed starts and includes all pairs in its denominator. One zero-shot pair and two demonstration pairs had a malformed member. In each condition just one pair had two correct starts.

Across histories, **189 of 192 targets kept the same first rule**. Of the 47 zero-shot successes, 36 failed under all three histories and four succeeded under all three. Of the 145 zero-shot failures, four succeeded under all three. These are repeated measurements on 48 graphs.

| Eight examples minus zero, paired by target | Change in percentage points | Exploratory 95% interval |
|---|---:|---:|
| Exact proof | −17.9 | [−25.0, −11.6] |
| Correct start | −0.5 | [−1.7, +0.3] |
| Both starts in first two slots | +19.6 | [+4.7, +34.2] |

Each contrast averages the three histories within target before subtracting its zero-shot score. We resample 16 base categories with all their variants together, using 5,000 percentile bootstrap draws. The intervals are descriptive. Vocabulary is reused and these diagnostics were selected after seeing the results. Adding demonstrations changes length, content and exposure to solved outputs together.

## The second rule often restarts the proof

In the *onions* puzzle the model must reach class 435. Rule 5 maps onions to vegetables. Rule 8 maps onions to fruits. Once rule 5 has been used, rule 7 is the only continuation from vegetables.

| Prompt | Returned IDs |
|---|---|
| z0078, no examples, correct | `[5, 7, 12, 9]` |
| p0516, 2/8 helpful | `[5, 8, 15, 4, 11, 10]` |
| p0078, 4/8 helpful | `[5, 8, 15, 4, 11, 10]` |
| p0183, 6/8 helpful | `[5, 8, 15, 4, 11]` |

Tracing the chosen path even when it heads toward the wrong endpoint, 61 zero-shot and 304 demonstration replies first broke at step two. Of these, 59 and 290 respectively listed both competing starts. **All 349 listed them in display order.** In 21 and 56 replies respectively, removing the first ID would leave an exact proof. We retain the original strict score throughout. These outputs cannot tell us whether the model was searching, restarting or simply copying.

The demonstrations all contain three steps and IDs 1–12. Only 55/576 demonstration replies had exactly three IDs, and 513/576 used an ID above 12. Five repeated an ID, seven used an ID absent from the target and none hit the output limit. Simple imitation of the three-step format cannot explain most errors.

## What this says about semantic bias

The zero-shot semantic advantage over the permuted control was +3.1 percentage points [−4.2, +10.4]. Raising cue reliability from 2/8 to 6/8 changed cue choice by +1.0 points [−2.1, +4.2] after subtracting the change in controls. See the [original paired report](../runs/qwen35_4b/pilot/combined-report.md). The pilot provides little evidence that the model learned to exploit a familiar association while preserving performance on exceptions. With paired success at zero, that measure is currently too insensitive for small effects.

Reproduce from the repository root with `python3 -m study.prepare` followed by `python3 -m study.diagnose`. The latter verifies matching manifests and target text, scores the saved replies, and writes per-response traces to `build/diagnostics.jsonl`. No GPU is required.

## Experiment 02 · Separate display order from rule number

Keep the same 192 targets, no demonstrations, greedy decoding and the original [Qwen configuration](../configs/qwen35_4b_pilot.yaml). Each target appears in four layouts. Only the two legal starting rules move or exchange IDs. The other rules, underlying graph and goal are fixed. One layout per target repeats the original. The solver checks each rendered puzzle and maps the answer back to the printed IDs.

| Layout for the designated branch | Lower ID | Higher ID |
|---|---|---|
| Appears first | Both cues favor it | Order favors it |
| Appears second | Number favors it | Neither cue favors it |

The primary comparisons are the change in designated-branch choice when printed first versus second, averaging over number, and when numbered lower versus higher, averaging over position. Also inspect which ID comes first when both are emitted in the two disagreement layouts. Compare semantic and control accuracy across matched layouts and check paired success. A preference shift alone cannot establish improved reasoning.

When order and ID disagree, the two rules also break the otherwise ascending numbering pattern. Check unusable starts and proof accuracy for a format penalty. If the results depend strongly on that mismatch, replicate with all IDs randomly assigned. If first choices track layout even when the goal changes, test choosing between complete candidate paths on fresh graphs before scaling the original study.

From the project root on Bender after pulling the code, run

```bash
mkdir -p logs
sbatch bender/qwen35_order.sh
```

The job sources `bender/setup.sh`, prepares 768 prompts, generates replies and scores them under `runs/qwen35_4b/order/`. Inspect `report.md` and retain the manifest and raw replies. This exploratory follow-up reuses the pilot graphs. Reserve fresh graphs for confirmation.
