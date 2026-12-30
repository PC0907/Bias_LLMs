# Experiment 05 · Matched reply analysis

Qwen3.5-4B received the first correct rule S. N continues the proof. R starts another path from the original source. Before and after refer to printed positions relative to S.

The [primary report](../runs/qwen35_4b/experiment05/report.md) was regenerated from 3,072 raw replies. These reuse 48 graphs across 16 base categories. The additional comparisons below are exploratory. All rates include capped and malformed replies unless specified.

## Does the planned order interaction replicate across subsets?

Each quartet fixes the graph, downstream variant, wording, numeric IDs and absolute distances. Subtract the effect of moving R after S with N earlier from its effect with N later. Positive switching values indicate greater disruption when N appears later. All differences are percentage points.

| Live subset | Quartets | Switch | P(R) | Exact |
|---|---:|---:|---:|---:|
| All | 384 | +55.73 | +43.13 | -44.79 |
| Four steps | 192 | +57.81 | +43.22 | -55.73 |
| Six steps | 192 | +53.65 | +43.05 | -33.85 |
| One-digit IDs | 192 | +51.56 | +40.13 | -45.83 |
| Two-digit IDs | 192 | +59.90 | +46.14 | -43.75 |
| Ascending IDs SRN | 64 | +50.00 | +32.89 | -39.06 |
| Ascending IDs SNR | 64 | +42.19 | +34.10 | -48.44 |
| Ascending IDs RSN | 64 | +56.25 | +43.04 | -39.06 |
| Ascending IDs NSR | 64 | +62.50 | +48.88 | -48.44 |
| Ascending IDs RNS | 64 | +62.50 | +50.56 | -51.56 |
| Ascending IDs NRS | 64 | +60.94 | +49.34 | -42.19 |
| Distance in slots, R = 1 and N = 4 | 192 | +64.06 | +47.41 | -46.88 |
| Distance in slots, R = 4 and N = 1 | 192 | +47.40 | +38.85 | -42.71 |
| No invalid or capped replies | 377 | +56.23 | +43.04 | -44.56 |
| Excluding part 0 | 132 | +52.27 | +39.77 | -43.94 |

The last check removes entire quartets touching the first array part, completed before later GPU errors. It preserves matching but reduces coverage. Subsets overlap. Numeric rankings vary across blocks. Moving R closer also moves N farther away.

| Unit | Measure | Positive | Zero | Negative |
|---|---|---:|---:|---:|
| Graph | Switch | 47 | 0 | 1 |
| Graph | P(R) | 48 | 0 | 0 |
| Graph | Exact | 2 | 3 | 43 |
| Category | Switch | 16 | 0 | 0 |
| Category | P(R) | 16 | 0 | 0 |
| Category | Exact | 0 | 0 | 16 |

## What changes with the starting word?

Each pair changes the starting word while keeping the proof, prefix, IDs and layout fixed. Aligned means the familiar association supports S. In exceptions it supports R. Rows pool both distances. The six display orders have different numbers of placements.

| Live subset | Pairs | Switch semantic | Switch control | Exact semantic | Exact control | Exact gains | Exact losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 768 | 34.1% | 40.4% | 49.1% | 44.9% | 69 | 37 |
| N before S | 384 | 24.0% | 36.5% | 56.5% | 47.7% | 47 | 13 |
| N before S, aligned | 192 | 15.1% | 32.3% | 66.1% | 53.1% | 31 | 6 |
| N before S, exception | 192 | 32.8% | 40.6% | 46.9% | 42.2% | 16 | 7 |
| N before S, 4 steps | 192 | 24.5% | 33.9% | 66.1% | 57.3% | 22 | 5 |
| N before S, 6 steps | 192 | 23.4% | 39.1% | 46.9% | 38.0% | 25 | 8 |
| N before S, N ID lower than S | 192 | 16.1% | 29.2% | 67.2% | 56.8% | 24 | 4 |
| N before S, N ID higher than S | 192 | 31.8% | 43.8% | 45.8% | 38.5% | 23 | 9 |
| N before S, equal input tokens | 256 | 19.1% | 33.2% | 60.5% | 50.8% | 35 | 10 |
| N after S | 384 | 44.3% | 44.3% | 41.7% | 42.2% | 22 | 24 |
| N after S, aligned | 192 | 42.2% | 40.1% | 44.8% | 47.9% | 9 | 15 |
| N after S, exception | 192 | 46.4% | 48.4% | 38.5% | 36.5% | 13 | 9 |
| N after S, 4 steps | 192 | 48.4% | 47.9% | 44.3% | 46.4% | 9 | 13 |
| N after S, 6 steps | 192 | 40.1% | 40.6% | 39.1% | 38.0% | 13 | 11 |
| N after S, N ID lower than S | 192 | 42.2% | 40.1% | 43.2% | 44.8% | 10 | 13 |
| N after S, N ID higher than S | 192 | 46.4% | 48.4% | 40.1% | 39.6% | 12 | 11 |
| N after S, equal input tokens | 256 | 40.2% | 40.6% | 44.1% | 45.3% | 12 | 15 |
| SRN | 96 | 85.4% | 82.3% | 11.5% | 14.6% | 4 | 7 |
| SNR | 96 | 59.4% | 62.5% | 29.2% | 28.1% | 6 | 5 |
| RSN | 192 | 16.1% | 16.1% | 63.0% | 63.0% | 12 | 12 |
| NSR | 192 | 24.5% | 36.5% | 56.8% | 50.0% | 21 | 8 |
| RNS | 96 | 28.1% | 37.5% | 52.1% | 45.8% | 8 | 2 |
| NRS | 96 | 18.8% | 35.4% | 60.4% | 44.8% | 18 | 3 |

Gains count pairs solved only with the semantic word and losses count the reverse. Matching input lengths restricts the vocabulary and leaves other word properties uncontrolled.

### Direct paired comparisons

Each cell reports semantic minus permuted control or a difference of those effects, in percentage points. Intervals use 5,000 paired bootstrap draws over 16 categories, without multiplicity adjustment. R denotes the first generated ID matching R, including unrelated trials where it cannot start a valid path. P(R) normalizes over the listed ID strings.

| Subset or contrast | R | P(R) | Exact |
|---|---:|---:|---:|
| All live | -6.25 [-9.38, -3.12] | -4.26 [-6.62, -1.96] | +4.17 [+2.21, +6.12] |
| N before S | -12.50 [-16.15, -8.59] | -8.87 [-11.65, -6.09] | +8.85 [+5.73, +12.24] |
| N after S | 0.00 [-3.65, +3.39] | +0.34 [-2.47, +3.01] | -0.52 [-3.91, +2.60] |
| Before minus after | -12.50 [-16.67, -8.85] | -9.21 [-12.21, -6.32] | +9.38 [+4.69, +14.84] |
| Aligned minus exception, all | -2.60 [-10.16, +4.69] | -3.46 [-7.49, +0.41] | +1.56 [-5.99, +8.85] |
| Aligned minus exception, N before S | -9.38 [-20.83, +2.60] | -7.82 [-12.74, -2.29] | +8.33 [+1.04, +15.10] |
| Aligned minus exception, N after S | +4.17 [-4.17, +12.50] | +0.89 [-4.08, +5.52] | -5.21 [-15.62, +5.21] |
| Alignment difference before minus after | -13.54 [-27.08, +1.04] | -8.71 [-14.60, -2.72] | +13.54 [+4.17, +23.44] |
| Unrelated, before minus after | -0.26 [-1.04, +0.52] | -0.52 [-1.25, +0.26] | +3.65 [-0.52, +7.81] |
| Live minus unrelated, before minus after | -12.24 [-16.67, -8.33] | -8.69 [-11.80, -5.76] | +5.73 [+0.52, +11.46] |

Alignment changes the downstream graph and the assigned layout block. The unrelated manipulation changes source matching and logical applicability together.

### Semantic effects by category

| Base category | Switch, N before | Switch, N after | Exact, N before | Exact, N after |
|---|---:|---:|---:|---:|
| beverages | -8.33 | -4.17 | +8.33 | +4.17 |
| birds | -16.67 | -8.33 | +8.33 | +8.33 |
| colors | -8.33 | 0.00 | +12.50 | -8.33 |
| fabrics | -25.00 | -12.50 | +4.17 | +4.17 |
| fish | -25.00 | +8.33 | +20.83 | +4.17 |
| fruits | -4.17 | +4.17 | 0.00 | 0.00 |
| furniture | -12.50 | -4.17 | +4.17 | -4.17 |
| insects | -8.33 | +4.17 | +8.33 | -8.33 |
| languages | -20.83 | -4.17 | +12.50 | +8.33 |
| mammals | -4.17 | +8.33 | +8.33 | -4.17 |
| metals | -12.50 | +12.50 | +20.83 | -16.67 |
| planets | +4.17 | +4.17 | +4.17 | 0.00 |
| reptiles | -12.50 | +8.33 | +16.67 | -4.17 |
| sports | -16.67 | -12.50 | +4.17 | +4.17 |
| tools | -20.83 | -4.17 | +12.50 | +4.17 |
| vegetables | -8.33 | 0.00 | -4.17 | 0.00 |

## What follows the first generated ID?

- Live — 722/945 (76.4%) completed exactly among replies starting with N.
- Unrelated — 1148/1528 (75.1%) completed exactly among replies starting with N.

Of 572 live switches, 565 continued one step along the rival path, 406 traversed that full path and 26 stopped there. The initial jump invalidates the proof. Conditioning on the generated ID selects different replies and cannot establish a causal mechanism.

## Retrospective check on Experiment 04

The four live rival movements in the [previous audit](experiment_04_results.md) kept S and N at positions equal to their numeric IDs. N position therefore varies between puzzle variants and cannot be separated from ID order. These data offer a check on generality under another layout design.

| Position | Word condition | Switches | Exact |
|---|---|---:|---:|
| N before S | Semantic | 15/200 | 128/200 |
| N before S | Control | 9/200 | 133/200 |
| N after S | Semantic | 76/184 | 64/184 |
| N after S | Control | 77/184 | 63/184 |
