# Experiment 05 · Where does a supplied proof go next?

The [Experiment 04 audit](experiment_04_results.md) found an exploratory split. When the competing rule followed the supplied start, switching reached 151/184 when the correct next rule also appeared later and 17/200 when it appeared earlier. In those comparisons the next rule's position and number varied together. Here each block keeps the printed IDs and prefix fixed while changing the display order.

## Design

**S** is the supplied correct starting rule. **R** is its rival, another rule from the original starting label. **N** is the unique correct continuation from the destination of S. The assistant prefix already contains S and a comma. The model generates the rest of the array.

| Display order | R relative to S | N relative to S | Layouts per case |
|---|---|---|---:|
| SRN | After | After | 1 |
| SNR | After | After | 1 |
| RSN | Before | After | 2 |
| NSR | After | Before | 2 |
| RNS | Before | Before | 1 |
| NRS | Before | Before | 1 |

S stays at an interior slot. R and N are one and four rule slots from S, with both distance assignments tested for every pair of directions. The two opposite-side orders each occur twice because changing the distances preserves the order. Only R, N and disconnected fillers move. All eight layouts use the same answer and numeric assignment. A matched control changes only the source of R to an unrelated word. Its ID and destination remain unchanged.

The design uses 48 fresh graphs with the previous vocabulary, two downstream variants (aligned and exception), semantic and permuted starting words, live and unrelated rival conditions, and eight layouts per case. This yields **3,072 inputs**. The 16 categories and 48 words are repeated. Each alignment and depth combination balances the six numeric rankings of S, R and N. The three IDs have equal digit counts within a block. The runner checks candidate tokenization on the cached tokenizer. Presentation order and numeric rank are separate factors. Switching between downstream variants also changes the layout block, so the primary comparison stays within a variant.

## Probability measurement

For each user message and supplied prefix, the [runner](../study/next_rule.py) reads all 16 or 24 printed rule IDs directly from the puzzle. It never loads the answer key. Each candidate string contains one space, the decimal ID and a comma, as in ` 12,`. This matches the next-ID formatting in all 2,496 Experiment 04 replies. The comma separates overlapping candidates such as ` 1,` and ` 12,`.

For each ID the runner sums token log probabilities by teacher forcing the candidate after the same chat prefix. It scores every token including whitespace and delimiter, without length normalization. Separate greedy decoding uses the original prefix and a 64-token budget.

- `rule_logprobs` in the raw replies contains natural log probabilities for the canonical strings. Exponentiate for raw probabilities.
- `mass` in the scored rows is their total probability. Other spacing, premature stopping, invalid IDs and other tokenizations can consume the remaining mass. Check mass before interpreting normalized values.
- `rule_probs` normalizes over all listed strings. `p_next` and `p_rival` select N and R. The mean of `log_odds` summarizes ln(P(R)/P(N)) across inputs. A positive value favors R. Greedy token decoding can differ from the most probable complete ID.
- `target_next` records R as the first generated ID of a parsed sequence. In unrelated layouts this is an ID emission, not a legal starting branch. Malformed outputs remain in the denominator. `follow` checks the next link after a live switch, and `correct` requires the entire proof.

## Analysis plan before GPU inference

The primary contrast measures whether moving R from before S to after S increases greedy switching more when N is later than S than when N is earlier. Compute both movements at matched distances, average the two distance assignments, and subtract the earlier-N movement from the later-N movement. Compare that interaction with the same measurement for the unrelated replacement. No raw pooling of the six order means is used.

Secondary measures are the interactions in normalized R and N probability, log odds, and exact completion. The semantic-minus-control results are split by alignment and average all eight placements with a live rival. The report uses 5,000 bootstrap draws over 16 category means with paired variants together. The intervals are exploratory and unadjusted. A positive interaction would support a behavioral dependence on relative rule placement. It cannot establish the internal computation. This run tests the cached Qwen3.5-4B checkpoint only.

## Bender runbook

Use the repository root on Bender. The [job](../bender/qwen35_exp05.sh) sources `bender/setup.sh`, uses the existing cache and loads the [YAML config](../configs/qwen35_4b_exp05.yaml). The CPU check validates the generated data, snapshot, template and candidate strings. It does not load the full model.

```bash
mkdir -p logs
bash bender/qwen35_exp05.sh --check && sbatch bender/qwen35_exp05.sh
squeue -u "$USER"
```

The array has four 768-input tasks, with at most one running at a time. Each reserves one A40 for up to three hours. The limit is per task and is not a runtime prediction. Monitor `logs/slurm-ARRAYID_TASKID.out` and the corresponding `.err` file. Inspect the printed seconds per prompt. Each completed batch is saved atomically.

The final task to finish merges all four parts automatically. Earlier tasks print a waiting message and exit. If one task times out, resume only that index after it exits, for example `sbatch --array=2 bender/qwen35_exp05.sh`. Preserve the code, config, cache and runtime. Use a fresh `RUN_ROOT` for a changed run. If necessary, assemble completed parts manually with the existing environment via `python3 -m study.experiment05 --merge runs/qwen35_4b/experiment05`.

Read `runs/qwen35_4b/experiment05/report.md`. Preserve the manifest, merged replies, scored rows, summary and report. The part files duplicate the merged replies and can remain on Bender. To reproduce the summary from the manifest and merged replies on the Mac, run

```bash
python3 -m study.experiment05
python3 -m study.experiment05 --report runs/qwen35_4b/experiment05
```
