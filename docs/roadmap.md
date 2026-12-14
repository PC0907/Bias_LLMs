# Research decisions

## The first question

Can a model use a familiar association to choose a productive proof branch and still change its choice when downstream evidence flips? A change in branch frequency by itself does not establish better reasoning.

This is an exploratory pilot. Freeze a separate evaluation set and analysis plan after using these results to select difficulty, prompts and model families. Keep the current seed and any failed runs.

## Reading the first results

| Observation | Plausible explanation | Next experiment |
|---|---|---|
| Output format or first-rule legality fails often | Instruction following or decoding limits obscure proof quality | Inspect raw replies, try a simpler response format on development items and repeat every condition. |
| High accuracy on familiar paths with similar losses on exceptions | A preference changes where errors occur | Compare with a fixed cue policy and measure performance under a reliability reversal. |
| Demonstrations change first-rule preference more in semantic than control puzzles | The examples influence cue use | Vary example order, match arbitrary cues for predictiveness and test explicit reliability information. |
| Paired success rises while exception accuracy holds up | A semantic association may aid proof construction | Replicate on held-out graphs, new vocabulary, a second checkpoint family and natural multi-hop evidence selection. |
| Little response to demonstration reliability | The cue may be weak, or the task too easy or hard | Test independent word associations and score choice between the two legal first steps separately. |

The pilot has 16 category clusters and one graph per base word. Effects are exploratory. Confidence intervals resample base categories and preserve matched comparisons. Reused words in the control, shared templates and repeated demonstrations limit independence. A different seed changes the graphs but reuses the vocabulary. The zero-example contrast also changes context length and exposure to formatting. Use the matched 4/8 history to help diagnose these confounds.

## A more ambitious follow-up

Separate generating a candidate from checking it. Give the model the same proof task in familiar and permuted language. Freeze a balanced set of correct proofs and single-edge corruptions. Independently randomize whether the verifier sees familiar or permuted labels, retaining rule IDs and logical structure. Compare a 2 × 2 design with equal token budgets and an independent symbolic validator. Track proposal quality, false acceptance and false rejection separately. An interaction that repeats on natural evidence chains would be more informative than another aggregate benchmark score.

## Mechanistic work, if the behavior replicates

If demonstration history consistently shifts the first choice, hold the test puzzle fixed and exchange activations between the high- and low-reliability contexts at the boundary before the question. Score both directions. Compare against same-history swaps, random layer controls, matched token positions, the permuted setting and fresh words. A change in first-choice preference with unchanged proof success would establish a narrower effect than better reasoning. A null result at a single boundary position cannot rule out distributed representations. Select layers on development items and reserve separate cases for confirmation.

Relevant precedents include [syllogistic reasoning circuits](https://aclanthology.org/2025.findings-acl.525/), [conditional steering of content effects](https://arxiv.org/abs/2505.12189) and [representations of plausibility and validity](https://aclanthology.org/2026.findings-acl.454/). Steering alone has close precedent. Test a specific explanation that predicts when an intervention helps and when it hurts.

## Run log template

Record date, hypothesis, frozen data hashes, config, model revision, environment, job IDs, outcome, failures and the next decision. Label exploratory changes. Archive manifests, raw responses, full evaluation code and analysis alongside any result chosen for a paper.
