# Experiment 04 · Which rule comes next?

## What the data support

The [primary report](../runs/qwen35_4b/experiment04/report.md) measures the effect of moving a competing rule across a supplied correct start in Qwen3.5-4B. The [matched reply audit](experiment_04_results.md) traces individual changes. Regenerate the audit with `python3 -m study.experiment04_diagnostics` from the repository root at the Experiment 04 runner revision.

Moving the competitor later increased immediate switches by 41.4 percentage points, with an exploratory category bootstrap interval of +36.2 to +46.6. Accuracy fell by 27.1 points. Changing the competitor's source to an unrelated noun eliminated target-ID emissions in all 960 replacement trials. This replacement changes both the surface word and which rules can start at the given node. It cannot isolate lexical matching from rule applicability.

The semantic comparison yielded no clear evidence of protection. With a later competitor and a familiar correct start, the semantic-minus-control switch difference was +4.2 points [−2.1, +10.4]. The original question about helpful bias remains open.

### A matched case

In the lemonade graph, rule 9 maps lemonade to beverages and rule 14 continues from beverages. Rule 12 maps lemonade to sports unless its source is replaced. Every response below began with the supplied prefix `[9,` and the target sequence was `[9, 14, 2, 6]`.

| ID | Rule 12 | Reconstructed response |
|---|---|---|
| e4_0782 | One slot before rule 9 | `[9, 14, 2, 6]` |
| e4_0429 | One slot after rule 9 | `[9, 12, 1, 15, 4, 3, 5, 13, 6]` |
| e4_0426 | One slot after, source replaced with lanterns | `[9, 14, 2, 6]` |

In the middle response the final ID matches the gold answer, but the jump from rule 9 to rule 12 is disconnected. Endpoints alone miss the error.

## Closest work found

This targeted review covers synthetic proof generation, graph ordering, distractors and multi-hop evidence. It does not establish priority.

| Primary source | Relevant overlap | Distinction to test |
|---|---|---|
| [Saparov and He, PrOntoQA](https://arxiv.org/pdf/2210.01240) | Formal evaluation of generated proofs, misleading deductions and changes in ontology traversal order. | Here the wrong initial edge is emitted after another start was supplied, making the transition itself invalid under the chain task. |
| [Chen et al., Premise Order Matters](https://arxiv.org/abs/2402.08939) | The order of premises relative to proof steps affects reasoning accuracy. | Keep every proof line fixed while shifting a single alternative plus a matched filler. |
| [Ge et al., Can Graph Descriptive Order Affect Solving Graph Problems with LLMs?](https://aclanthology.org/2025.acl-long.321/) | Graph serialization affects performance across graph tasks. | Use the same graph and answer prefix and identify the first wrong transition. |
| [Yang et al., GSM-DC](https://aclanthology.org/2025.emnlp-main.674/) | Controlled distractors in symbolic arithmetic graphs can affect path choice and computation. | Measure whether an invalid transition is followed by a locally connected competing path. |
| [Masking in Multi-hop QA](https://aclanthology.org/2025.acl-long.869/) | Varying the order of evidence documents changes multi-hop reasoning accuracy. | Test joint placement of the correct continuation and an attractive but disconnected alternative. |
| [Cuconasu et al., Do RAG Systems Really Suffer From Positional Bias?](https://aclanthology.org/2025.emnlp-main.1422/) | Where relevant and distracting passages appear can change their influence. | A controlled result in numbered rules needs a separate transfer experiment before making claims about retrieval systems. |
| [CRiT-QA, preprint](https://arxiv.org/abs/2607.10562) | Multiple plausible alternative chains diverge at different hops. | A promising transfer setting would let us score the first divergence as well as the final answer. |

The most defensible question is whether a model abandons a supplied valid path in a predictable way when two rules compete for the next output, and whether the effect persists across output formats. The proposed contribution depends on replication and effective controls. Existing work already establishes premise-order sensitivity and distractor effects.

## Proposed next test

The largest exploratory split appears when the rival is later. Switching reached 151/184 with the correct continuation later than the supplied rule and 17/200 with it earlier. The continuation always sits on the line equal to its ID. Its order also covaries with graph structure. These subgroups were selected after inspecting results.

1. Use fresh graphs. For each graph, fix the supplied rule at a central slot. Cross the side of the rival and the side of the correct next rule. Balance their distances and relative order when both are on the same side. Exchange positions only with disconnected fillers.
2. Assign numeric IDs independently of printed positions. Counterbalance which of the three focal IDs is smallest. Use the same IDs for all position comparisons in a block. Match output token lengths where feasible.
3. Retain the unrelated-source control. Repeat on a second model family. A small additional test returning node labels instead of rule IDs would probe list-format dependence.
4. Predefine the primary contrast as the after-minus-before switch difference for a later continuation minus the same difference for an earlier continuation. Compute it within graph, then aggregate by category. Report exact proof accuracy and the next valid link after a switch as secondary outcomes.

This test addresses the order and numbering confound. A later study can isolate source-word overlap from logical applicability by explicitly defining equivalent labels and including matched non-equivalent controls.
