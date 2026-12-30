# Experiment 04 · Moving the competing rule

All trials start with the correct ID supplied. Near and far mean one and four rule slots away.
Target is the original competing ID. On unrelated trials it starts elsewhere. On removed trials it is absent.
Follow counts immediate switches followed by the next rule of that branch. A dash means no live competitor.

| Condition | N | Exact | Correct next | Target next | Follow / switches | Full rival chain | Format errors | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 192 | 106/192 (55.2%) | 161/192 (83.9%) | 31/192 (16.1%) | 31/31 | 19 | 0 | 0 |
| removed | 192 | 121/192 (63.0%) | 191/192 (99.5%) | 0/192 (0.0%) | — | — | 0 | 0 |
| unrelated | 192 | 120/192 (62.5%) | 192/192 (100.0%) | 0/192 (0.0%) | — | — | 0 | 1 |
| swap_near | 192 | 104/192 (54.2%) | 159/192 (82.8%) | 30/192 (15.6%) | 30/30 | 19 | 2 | 2 |
| swap_far | 192 | 107/192 (55.7%) | 157/192 (81.8%) | 34/192 (17.7%) | 34/34 | 19 | 1 | 2 |
| rival_before_near | 192 | 124/192 (64.6%) | 186/192 (96.9%) | 4/192 (2.1%) | 4/4 | 1 | 0 | 0 |
| rival_before_far | 192 | 122/192 (63.5%) | 184/192 (95.8%) | 5/192 (2.6%) | 5/5 | 3 | 0 | 0 |
| rival_after_near | 192 | 70/192 (36.5%) | 101/192 (52.6%) | 88/192 (45.8%) | 88/88 | 58 | 1 | 1 |
| rival_after_far | 192 | 72/192 (37.5%) | 111/192 (57.8%) | 80/192 (41.7%) | 80/80 | 53 | 0 | 0 |
| unrelated_before_near | 192 | 121/192 (63.0%) | 192/192 (100.0%) | 0/192 (0.0%) | — | — | 0 | 1 |
| unrelated_before_far | 192 | 122/192 (63.5%) | 192/192 (100.0%) | 0/192 (0.0%) | — | — | 0 | 0 |
| unrelated_after_near | 192 | 122/192 (63.5%) | 192/192 (100.0%) | 0/192 (0.0%) | — | — | 0 | 0 |
| unrelated_after_far | 192 | 125/192 (65.1%) | 192/192 (100.0%) | 0/192 (0.0%) | — | — | 0 | 0 |

## Matched contrasts

Percentage points with exploratory 95% intervals from 5,000 category bootstrap draws.
Movement means after minus before the fixed correct rule, averaged over both distances unless specified.

| Contrast | Target next | Exact proof |
|---|---:|---:|
| Rival after minus before | +41.4 [+36.2, +46.6] | -27.1 [-34.6, -20.6] |
| Unrelated after minus before | +0.0 [+0.0, +0.0] | +1.0 [-3.4, +4.9] |
| Rival movement minus unrelated movement | +41.4 [+36.2, +46.6] | -28.1 [-35.4, -21.6] |
| Rival after minus before, near | +43.8 [+38.0, +49.0] | -28.1 [-37.5, -19.8] |
| Rival after minus before, far | +39.1 [+32.8, +45.8] | -26.0 [-33.9, -18.8] |
| Rival movement, far minus near | -4.7 [-10.4, +1.6] | +2.1 [-5.7, +9.9] |
| Removed minus baseline | -16.1 [-24.0, -8.3] | +7.8 [+0.0, +15.1] |
| Unrelated minus baseline | -16.1 [-24.0, -8.3] | +7.3 [-1.6, +15.1] |
| Unrelated swaps minus baseline | +0.5 [-2.6, +3.6] | -0.3 [-7.0, +6.8] |

## Semantic minus control with a live competitor

Both distances pooled. Aligned means the supplied rule leads to the familiar category.

| Familiar path | Rival position | Switch | Exact proof |
|---|---|---:|---:|
| Exception | before | +0.0 [-4.2, +4.2] | +3.1 [-2.1, +8.3] |
| Exception | after | +0.0 [-6.2, +6.2] | -1.0 [-9.4, +8.3] |
| Aligned | before | +1.0 [+0.0, +3.1] | -5.2 [-14.6, +4.2] |
| Aligned | after | +4.2 [-2.1, +10.4] | -1.0 [-7.3, +4.2] |
