# Experiment 04 · Matched reply analysis

Exploratory analysis of Qwen3.5-4B. Each row pair fixes the graph, downstream swap, starting word,
numeric IDs, supplied prefix and distance. Moving the rival exchanges its position with an off-path rule.
The 384 comparisons reuse 48 graphs and 16 categories. All outcomes retain malformed or capped replies.

## Moving the competitor from before to after the supplied rule

| Subset | Switch before | Switch after | Exact before | Exact after |
|---|---:|---:|---:|---:|
| All | 9/384 (2.3%) | 168/384 (43.8%) | 246/384 (64.1%) | 142/384 (37.0%) |
| Four steps | 2/192 (1.0%) | 76/192 (39.6%) | 152/192 (79.2%) | 94/192 (49.0%) |
| Six steps | 7/192 (3.6%) | 92/192 (47.9%) | 94/192 (49.0%) | 48/192 (25.0%) |
| Semantic | 5/192 (2.6%) | 86/192 (44.8%) | 122/192 (63.5%) | 70/192 (36.5%) |
| Control | 4/192 (2.1%) | 82/192 (42.7%) | 124/192 (64.6%) | 72/192 (37.5%) |
| Smaller rival ID | 8/192 (4.2%) | 104/192 (54.2%) | 111/192 (57.8%) | 50/192 (26.0%) |
| Larger rival ID | 1/192 (0.5%) | 64/192 (33.3%) | 135/192 (70.3%) | 92/192 (47.9%) |
| Correct next rule earlier | 7/200 (3.5%) | 17/200 (8.5%) | 139/200 (69.5%) | 122/200 (61.0%) |
| Correct next rule later | 2/184 (1.1%) | 151/184 (82.1%) | 107/184 (58.2%) | 20/184 (10.9%) |
| Neither capped nor malformed | 9/383 (2.3%) | 168/383 (43.9%) | 246/383 (64.2%) | 142/383 (37.1%) |

### Paired transitions

Switch means the first generated ID after the supplied prefix is the competing start.
Other includes all remaining failures. Rows are before outcomes and columns are after outcomes.

| Before | After exact | After switch | After other |
|---|---:|---:|---:|
| Exact | 131 | 98 | 17 |
| Switch | 1 | 5 | 3 |
| Other | 10 | 65 | 54 |

### Consistency across graphs and categories

- Switching across 48 graphs — 42 increased, 5 tied, 1 decreased.
- Exact accuracy across 48 graphs — 1 increased, 16 tied, 31 decreased.
- Switching across 16 categories — 16 increased, 0 tied, 0 decreased.
- Exact accuracy across 16 categories — 0 increased, 0 tied, 16 decreased.

| Category | Switch before | Switch after | Exact before | Exact after |
|---|---:|---:|---:|---:|
| beverages | 0/24 (0.0%) | 12/24 (50.0%) | 16/24 (66.7%) | 8/24 (33.3%) |
| birds | 0/24 (0.0%) | 9/24 (37.5%) | 16/24 (66.7%) | 10/24 (41.7%) |
| colors | 3/24 (12.5%) | 10/24 (41.7%) | 10/24 (41.7%) | 7/24 (29.2%) |
| fabrics | 0/24 (0.0%) | 9/24 (37.5%) | 13/24 (54.2%) | 8/24 (33.3%) |
| fish | 1/24 (4.2%) | 13/24 (54.2%) | 20/24 (83.3%) | 5/24 (20.8%) |
| fruits | 2/24 (8.3%) | 8/24 (33.3%) | 13/24 (54.2%) | 12/24 (50.0%) |
| furniture | 0/24 (0.0%) | 12/24 (50.0%) | 18/24 (75.0%) | 12/24 (50.0%) |
| insects | 0/24 (0.0%) | 5/24 (20.8%) | 14/24 (58.3%) | 8/24 (33.3%) |
| languages | 0/24 (0.0%) | 12/24 (50.0%) | 8/24 (33.3%) | 5/24 (20.8%) |
| mammals | 0/24 (0.0%) | 12/24 (50.0%) | 12/24 (50.0%) | 6/24 (25.0%) |
| metals | 0/24 (0.0%) | 11/24 (45.8%) | 15/24 (62.5%) | 9/24 (37.5%) |
| planets | 1/24 (4.2%) | 12/24 (50.0%) | 20/24 (83.3%) | 10/24 (41.7%) |
| reptiles | 0/24 (0.0%) | 13/24 (54.2%) | 21/24 (87.5%) | 8/24 (33.3%) |
| sports | 0/24 (0.0%) | 13/24 (54.2%) | 15/24 (62.5%) | 11/24 (45.8%) |
| tools | 2/24 (8.3%) | 9/24 (37.5%) | 17/24 (70.8%) | 11/24 (45.8%) |
| vegetables | 0/24 (0.0%) | 8/24 (33.3%) | 18/24 (75.0%) | 12/24 (50.0%) |

## Repeatability at one versus four slots

With the competitor after the supplied rule, 72 cases switched at both distances, 16 only near, 8 only far and 96 at neither distance. Each case fixes graph, alignment and content. These are measurements on the same puzzles.

## Where the sequence breaks

- Before — 246/370 (66.5%) completed among responses with the correct next ID.
- After — 142/212 (67.0%) completed among responses with the correct next ID.

These conditional rates select different outputs and cannot establish mediation.

Across all live-competitor layouts, 272 of 272 immediate switches then followed the competing branch. 172 traversed that full chain and 11 stopped there. A full chain can be followed by extra IDs. The initial jump invalidates the proof.

## Exploratory next-rule comparison

On 28 graphs the next rule appeared on different sides of the supplied start across downstream variants. The movement effect on switching was larger with a later next rule on 27 graphs, tied on 1 and smaller on 0.

The next rule stayed on the line equal to its ID. Its position and number are therefore confounded, and changing downstream variants also changes the correct branch. A new randomized layout test is needed.
