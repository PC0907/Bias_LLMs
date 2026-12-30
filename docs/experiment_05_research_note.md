# Experiment 05 · When does familiarity help a model stay on a proof path?

The strongest result concerns order. The most useful new hypothesis concerns familiarity. In this run the model benefited from a familiar association when it had to find the next rule **earlier in the list** than the supplied rule. The largest disruption from moving a rival occurred when the next rule appeared **later**. These two observations call for different tests.

[Design and planned contrasts](experiment_05.md) · [Primary report](../runs/qwen35_4b/experiment05/report.md) · [Matched reply audit](experiment_05_results.md)

## The planned order test

Qwen3.5-4B was given the correct first step S. The only legal continuation is N. The rival R is valid from the original start but cannot immediately follow S. Each comparison keeps the printed IDs and assistant prefix fixed. We moved R and N among reserved positions by exchanging them with off-path rules.

![Order effects on immediate switching and exact proofs](../output/experiment05/order-interaction.png)

When N appeared later than S, moving R from before S to after S raised switching by 56.25 percentage points. When N appeared earlier, the change was 0.52 points. The difference was **55.73 points** [49.48, 61.98]. The corresponding effect on exact completion was −44.79 points [−53.91, −36.98].

The switching interaction was positive for 47 of 48 graphs, all 16 categories and all six numeric rankings. It was +52.27 points in the 132 complete quartets that excluded Slurm part 0, which finished before subsequent jobs on the same node encountered ECC errors. This sensitivity check cannot certify hardware integrity.

The normalized probability of R showed a positive interaction in all 48 graphs. In 565 of 572 switches, the model then followed the next edge of the rival path. Only 26 replies stopped exactly at the end of that full rival path. The model often continues coherently for at least one step after a disconnected jump. These responses alone cannot tell us what the model represented internally.

## An exploratory semantic result

The planned analysis separated cases where familiarity supports S (aligned) from cases where it supports R (exception). Averaged over placements, the difference between their semantic gains in exact accuracy was only +1.56 points [−5.99, +8.85]. We then examined where N appeared. This split was selected after seeing the run. All intervals below are exploratory, with 5,000 paired bootstrap draws over 16 categories and no correction for multiple comparisons.

![Semantic effects on switching and exact proof accuracy](../output/experiment05/semantic-position.png)

| Position of N | Exact with familiar association | Exact with permuted word | Difference | Immediate switch difference |
|---|---:|---:|---:|---:|
| Before S | 217/384 | 183/384 | +8.85 pp | −12.50 pp |
| After S | 160/384 | 162/384 | −0.52 pp | 0.00 pp |

The direct before-minus-after difference in exact gains was **+9.38 points** [+4.69, +14.84]. When N preceded S, 47 pairs improved and 13 worsened. Both four-step and six-step proofs gained 17 exact completions each. Accuracy improved in 14 categories, tied in one and declined in one. The gain persisted in pairs with equal input token counts (+9.77 points) and with either numeric ordering of N and S. The starting word still changes, so token identity and other lexical properties remain possible explanations.

For earlier N, the gain was +13.02 points when S was familiar and +4.69 when R was familiar. Their difference was +8.33 points [+1.04, +15.10]. The second gain cautions against assuming that a familiar valid start accounts for the whole result. Downstream variants also differ in their layout assignments.

### A matched case

In the two replies below, S is rule 11, which maps the starting word to birds. Rule 16, printed immediately above it, continues from birds. The competing rule 13 maps the starting word to sports. The supplied prefix was `[11,` in both prompts. Only the starting word changed.

| Reply | Word | Normalized P(R) | Reconstructed proof |
|---|---|---:|---|
| e5_2722 | robins | 32.5% | `[11, 16, 2, 14]` |
| e5_2723 | hammers | 51.3% | `[11, 13, 10, 4, 15, 9]` |

The first proof is exact. The second jumps back to the original source, traverses the sports chain and adds another rule. This example was selected to illustrate a gain. The table above includes losses as well.

## Why replicate before making a claim about bias?

A retrospective check of Experiment 04 gave **128/200 versus 133/200** exact proofs for semantic and control words when N appeared earlier. The benefit in Experiment 05 did not appear there. In Experiment 04, N and S had IDs equal to their positions, their spacing varied across puzzles, and the side of N was fixed within a variant. The experiments also used different graphs. That comparison leaves several possible explanations open.

For Experiment 06, test one primary prediction on fresh graphs and held-out words. The semantic advantage in exact completion should be larger when N precedes S than when it follows S. Specify this contrast and the uncertainty calculation before inference. Keep both wordings, the same prefix and the same downstream proof for each layout comparison.

1. Cross the side of N with ID ordering within the same graph. Include a layout with IDs equal to positions and a shuffled-ID layout on the same displayed rules. Include both short and longer distances while holding the rival distance fixed.
2. Balance the side of R and compare a familiar supplied start, a familiar rival and a matched neutral word on the same graph. Rotate starting words across graphs, match input token counts and keep the category names fixed.
3. Treat switching, P(R), alignment and the planned order interaction as secondary checks. Use paired category-level estimates and report each model separately. Test another model family before generalizing.

If the semantic split disappears, report it as an exploratory finding specific to this run. The order result stands on a separate planned comparison.

## Reproduction

From the repository root, run `python3 -m study.experiment05_diagnostics`. Add `--figures` to recreate both PNG and PDF figures with Matplotlib. The audit regenerates prompts and keys in a temporary directory, verifies the inference source and dataset hashes, and re-scores the merged replies. It requires the same rendered report and discrete scores, with an absolute tolerance of 1e-12 for floating-point values. It reads the tracked Experiment 04 scored rows for the retrospective check. No GPU or new inference is needed.
