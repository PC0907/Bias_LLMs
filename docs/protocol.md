# When does a familiar association help a model construct a proof?

**Status** — Exploratory protocol. See the [first Qwen results and follow-up design](experiment_01.md).

## What would count as progress?

A model that preferentially starts with a familiar rule can score well whenever the test set rewards that preference. Can it use solved examples to adjust that preference and still follow the rules on exceptions? Test whether it can construct valid proofs on **both members of a matched pair**. A proof here is a checkable sequence of rule IDs. This measures behavior on a constrained task. It cannot establish the model's private reasoning process.

## Where the literature leaves us

| Study | Domain and manipulation | Implication for this project |
|---|---|---|
| [Dasgupta et al., PNAS Nexus 2024](https://arxiv.org/abs/2207.07051) | Natural language inference, syllogisms and Wason selection with different semantic content | Alignment between expectations and logic already affects performance. |
| [Saparov & He, ICLR 2023](https://arxiv.org/pdf/2210.01240) | PrOntoQA uses true, counterfactual and fictional ontologies with generated proofs. GPT-3 and InstructGPT were less prone to misleading steps in true ontologies. | Closest overlap. Varying ontology alone would largely replicate this result. |
| [Larger language models do in-context learning differently](https://arxiv.org/abs/2303.03846) | Flipped and arbitrary classification labels probe whether examples can override semantic expectations. | Here every demonstration is logically correct. Only the usefulness of a semantic association changes. |
| [SemEval 2026 Task 11](https://aclanthology.org/2026.semeval-1.450/) | Multilingual syllogism evaluation, with and without distracting premises | Separating plausibility and logical validity is already a benchmark objective. |
| [How Language Models Conflate Logical Validity with Plausibility, Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.454/) | Probing and steering representations of plausibility and validity | A behavioral study should avoid claims about internal mechanisms without additional interventions. |
| [Seemingly Plausible Distractors, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.147/) | Alternative plausible evidence chains in multi-hop reading comprehension | A candidate transfer setting for a replication with natural text. |
| [CRiT-QA, preprint](https://arxiv.org/abs/2607.10562) | Counterfactual multi-hop answers and distractor paths at different hops | Simply adding misleading paths to QA has close precedent. |

This is a targeted search. The potential contribution is the combination of controlled reliability in solved examples, matched exceptions, and independently checkable proof construction. A further novelty check is warranted before a full study.

## Pilot design

Each prompt includes eight solved examples and one new puzzle. Every edge is legal in its fictional world. The real-world association is irrelevant to formal validity, but it can be a statistical cue to which branch reaches a specified goal. Test words and categories are disjoint from the examples.

In prompts p0438 and p0533 the starting label is *robins* and the goal is *class 253*. The first legal rules are 4 (birds) and 16 (sports). Only two downstream rule destinations change. Both prompts contain exactly the same words. One proof is [4, 1, 6, 2], the other is [16, 13, 6, 2]. No knowledge of robins alone determines the proof.

| Factor | Levels |
|---|---|
| Base puzzles | 48 starting words across 16 categories, 24 four-step and 24 six-step puzzles |
| Solved examples | Familiar branch succeeds in 2, 4 or 6 of 8. Example order and vocabulary stay fixed for each base puzzle. |
| Test content | Familiar association available, or starting words permuted across categories so neither first step names the true category |
| Test outcome | The designated branch succeeds or fails, equally represented under every history |

That gives 576 separately presented prompts per model, grouped into 48 repeated-measures units. The **test split is always balanced** so the same test case can be evaluated under different histories. The example distribution is manipulated independently. The control preserves the marginal word inventory and proof structure. It may retain incidental associations. Inspect a sample and collect independent association judgments before a larger study.

## Running and scoring

The default dataset is in `pilot_data/`. To reproduce it elsewhere, run `python3 pilot.py fresh_directory` with Python 3.13. No third-party packages are required. Only pass the `prompt` string from prompts.jsonl to a model. Use a fresh context for every call, retain the ID locally and keep key.jsonl hidden. This original script only prepares or scores data. The [Bender runbook](../bender/README.md) covers the new inference runner. Log model version, template, decoding settings, token usage and truncation. Fix the generation budget across conditions.

Save one JSON object per line with an ID and the raw reply, for example `{"id":"p0438","response":"[4, 1, 6, 2]"}`. Run `python3 pilot.py pilot_data --replies replies.jsonl`. Each ID must occur exactly once. Malformed responses count as failures. Inspect the formatting rate before drawing conclusions.

- **path+ and path-** are exact proof success when the designated branch succeeds or fails. In control rows the designation is inherited from the paired semantic puzzle.
- **both** is the proportion of base puzzles with two correct proofs. A rule that always picks the same branch must score zero.
- **balanced** is the mean of path+ and path-. **weighted** estimates success for a hypothetical mixture with the example frequency. For control rows the weights are inherited for comparison.
- **firstA** is the fraction starting with the designated branch. **firstOK** is the fraction starting correctly. **badJSON** is the share of replies that fail the nonempty integer-list format.

**Offline checks.** All 576 unique prompts and their demonstrations were parsed and checked against the keys. Each pair differs in two rules, with the same word counts. Gold replies score 100% on both. A synthetic policy that always submits the proof from the positive member scores 50% balanced, 75% weighted under 6/8, and 0% on both. This is a diagnostic using the answer key, not a deployable solver or model result.

## Decision rule for the next experiment

1. **Did the examples affect the preference?** Compare firstA under 6/8 versus 2/8, subtracting the same change in the permuted control. Check for the intermediate 4/8 pattern. A flat response could reflect missed demonstration statistics. Test explicit reliability statements separately.
2. **Did proofs improve?** Compare both and balanced against the permuted control at each history and the 4/8 semantic baseline. Report the cost on exceptions separately. A gain confined to weighted scores supports a distribution-specific shortcut. An improvement on both is stronger behavioral evidence, though it could still reflect easier label tracking.
3. **Is it worth expanding?** Repeat a promising pattern on fresh graphs, new vocabulary and a second model family. If performance is near floor or ceiling, tune difficulty on separate development items. If only aggregate gains remain, stop the broad reasoning-improvement claim.
4. **For a full study**, use multiple demonstration orders, varied graph topologies, independently normed associations, the new no-example baseline, an arbitrary cue matched for predictiveness, and a nonsemantic proof solver as a ceiling. Compare a fixed history to an abrupt change in reliability. Replicate on multi-hop passages with gold evidence IDs and verified alternate paths. Estimate paired uncertainty by resampling categories with all their variants together. Use pilot variance to size a held-out study. Sixteen category clusters are too few for confident small-effect claims.

The [EMNLP 2026 call](https://2026.emnlp.org/calls/main_conference_papers/) includes empirical analysis and negative findings. The [ARR review form](https://aclrollingreview.org/reviewform) separately evaluates soundness and excitement. The strongest case would be a reproducible difference between learning a useful preference and retaining the ability to solve exceptions, with transfer beyond the synthetic template.
