# Experiment 03 · Position of the correct rule

Exploratory analysis after viewing aggregate results. Order refers to the correct rule among the two legal starts.
Order changes are second minus first in percentage points, paired within the same graph and numeric assignment.
Intervals use 5,000 draws over 16 categories. The main rates keep malformed and capped replies in the denominator.

## Matched order changes

First and second refer to the displayed position of the correct starting rule among the two starts.
Both content conditions, swap directions and ID assignments are included.

| Outcome | First | Second | Change and 95% interval |
|---|---:|---:|---:|
| Choose the correct start | 311/384 (81.0%) | 57/384 (14.8%) | -66.1 [-77.1, -54.4] |
| Generate an exact proof | 120/384 (31.2%) | 23/384 (6.0%) | -25.3 [-32.6, -18.2] |
| Complete an exact proof | 131/384 (34.1%) | 242/384 (63.0%) | +28.9 [+22.7, +35.9] |
| Generate the correct rule after the supplied start | 196/384 (51.0%) | 337/384 (87.8%) | +36.7 [+30.2, +43.5] |
| Generate the competing start immediately | 183/384 (47.7%) | 41/384 (10.7%) | -37.0 [-44.0, -30.2] |

### Same graph, same numeric IDs, same assistant prefix

Each cell counts paired forced continuations. Rows give the result with the correct rule earlier,
columns give the result with it later. Rival means the competing starting rule was emitted immediately.

| Earlier layout | Later exact | Later rival | Later other failure |
|---|---:|---:|---:|
| Exact | 115 | 8 | 8 |
| Rival | 114 | 29 | 40 |
| Other | 13 | 4 | 53 |

Across 48 base graphs, moving the correct start later improved the number of exact continuations on 38, left 8 tied and reduced it on 2. These are exploratory repeated comparisons.

### Does familiarity reduce immediate switches after a supplied start?

Differences below are semantic minus control in percentage points.

| Subset | Semantic | Control | Difference and 95% interval |
|---|---:|---:|---:|
| All | 107/384 | 117/384 | -2.6 [-7.3, +2.3] |
| Aligned | 47/192 | 58/192 | -5.7 [-12.0, +1.0] |
| Exception | 60/192 | 59/192 | +0.5 [-5.7, +6.8] |

## Results by alignment

| Familiar path | Task | First, semantic | First, control | Second, semantic | Second, control | Pooled change | Change in semantic advantage |
|---|---|---:|---:|---:|---:|---:|---:|
| Aligned | free | 32/96 | 25/96 | 12/96 | 4/96 | -21.4 [-30.7, -12.5] | +1.0 [-9.4, +11.5] |
| Aligned | choice | 83/96 | 81/96 | 20/96 | 14/96 | -67.7 [-77.6, -56.8] | +4.2 [-3.1, +11.5] |
| Aligned | forced | 35/96 | 26/96 | 62/96 | 60/96 | +31.8 [+18.2, +46.4] | -7.3 [-22.9, +7.3] |
| Exception | free | 30/96 | 33/96 | 3/96 | 4/96 | -29.2 [-40.6, -17.7] | +2.1 [-6.2, +11.5] |
| Exception | choice | 71/96 | 76/96 | 14/96 | 9/96 | -64.6 [-77.1, -51.0] | +10.4 [+4.2, +17.7] |
| Exception | forced | 36/96 | 34/96 | 60/96 | 60/96 | +26.0 [+15.1, +38.0] | -2.1 [-14.6, +9.4] |

## What follows the supplied rule?

Each row pools semantic and control trials. The competing rule starts at the original node, so emitting it immediately
after the supplied rule breaks the chain. Other failures at this step include unparseable replies.

| Familiar path | Correct rule | N | Exact | Correct next ID | Competing ID next | Other next-step failures | Malformed | Capped |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Aligned | First | 192 | 61 | 100 | 88 | 4 | 1 | 3 |
| Aligned | Second | 192 | 122 | 174 | 17 | 1 | 0 | 0 |
| Exception | First | 192 | 70 | 96 | 95 | 1 | 1 | 1 |
| Exception | Second | 192 | 120 | 163 | 24 | 5 | 1 | 1 |

## Competing ID immediately after the supplied rule

Second minus first, split by the numeric ID of the correct start. A negative change means more restarts when the correct rule appeared first.

- Aligned, correct ID lower — -35.4 [-52.1, -17.7]
- Aligned, correct ID higher — -38.5 [-53.1, -21.9]
- Exception, correct ID lower — -33.3 [-45.8, -20.8]
- Exception, correct ID higher — -40.6 [-54.2, -28.1]

## Free proofs with one extra starting rule

These are strict failures. The output is the competing start followed by the entire gold sequence.

- Semantic — 57/384
- Control — 61/384

## What follows two competing starts?

For a response beginning with both legal starts, trace the chain from the second ID through the printed rules.
A full chain may reach the wrong endpoint. An invalid jump between the two starts always fails strict scoring.
Earlier experiments reuse prompts or graphs and are shown separately.

| Run | Responses | Both starts | Next ID follows second | Full chain from second | Full chain and stops |
|---|---:|---:|---:|---:|---:|
| zero | 192 | 59 | 59 | 49 | 23 |
| pilot | 576 | 290 | 257 | 85 | 60 |
| order | 768 | 308 | 306 | 243 | 95 |
| Experiment 03 free | 768 | 328 | 328 | 268 | 122 |
| Experiment 03 forced | 768 | 224 | 224 | 159 | 6 |
