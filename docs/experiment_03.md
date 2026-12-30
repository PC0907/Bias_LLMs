# Experiment 03 · Choosing a branch and completing a proof

Does the advantage of a familiar association persist when the correct first rule is already supplied? Experiment 02 compared only the cases where both outputs happened to start correctly. This experiment supplies that start for every target in one condition.

## Design

Generate 48 fresh graphs with seed 310417, reusing the 16 categories and 48 starting words. Reverse the previous depth assignment, giving 24 four-step and 24 six-step graphs. These are new instances of the existing task with familiar vocabulary. They test replication within the template.

For each graph, cross the original and permuted starting words, the two downstream swaps, the two printed orders of the starting rules and both assignments of their numeric IDs. Each of the 768 puzzles appears in three separate contexts, for 2,304 inputs total. Every semantic and control pair has the same proof and shares a generation batch under the supplied configuration. Pair order and order within each pair are shuffled deterministically.

| Task | Model input | Strict success |
|---|---|---|
| Free | Full puzzle and original instructions | Entire ordered proof |
| Choice | Same puzzle with a request for a single first rule | One-element JSON array with the correct ID |
| Forced | Free prompt with the correct start inserted into the assistant turn after the chat template | Remaining rule IDs and closing bracket complete the exact proof |

For a gold proof of `[5, 7, 12, 9]`, the forced prefix is `[5,` and the model must generate ` 7, 12, 9]`. The saved reply separates the supplied prefix from generated text. No other answer IDs enter the model input. The inference runner reads the prompt file alone. The solver checks each layout independently using printed rule IDs.

## Analysis plan

- Compare exact semantic and control accuracy for each task. Include malformed replies in the denominator. The first generated rule in the forced arm is rule two of the proof.
- Compare the semantic advantage on free proofs with the advantage on forced proofs, paired by graph, swap and layout. A smaller gap after prefilling is consistent with a benefit during branch selection. Prefilling also shortens the output and fixes its opening syntax, so the comparison alone cannot establish a mechanism.
- Inspect the aligned and exception results separately. The targeted replication subset has the familiar rule correct and printed second. It contains 96 matched comparisons per task. Check both numeric layouts in the scored rows.
- Count success on both members of each downstream swap. In the forced task the correct branch is supplied for each member, so this measures continuation on both paths.
- Inspect format failures and output limits before interpreting differences. The free/forced comparison uses the same user instruction. Choice has a different instruction and output length. The 5,000 bootstrap draws resample 16 categories with all repeated variants together. Intervals are exploratory and unadjusted.

## Bender

From the repository root, use the existing environment and cached Qwen3.5-4B snapshot. The check verifies the prepared inputs, cache, chat template and prefix tokenization on CPU. Only submit if it succeeds.

```bash
mkdir -p logs
bash bender/qwen35_exp03.sh --check && sbatch bender/qwen35_exp03.sh
squeue -u "$USER"
```

The A40short job sources `bender/setup.sh` and uses `configs/qwen35_4b_exp03.yaml`. It reserves one GPU for up to three hours. Generation is greedy with thinking disabled and a 64-token generation limit. If interrupted, resubmit the same job with unchanged settings, runner and hardware to resume from the last saved batch.

Read `runs/qwen35_4b/experiment03/report.md` and keep `manifest.json`, `replies.jsonl`, `scored.jsonl` and `summary.json` together. The run is separate from previous outputs and ignored by Git by default. To regenerate the report without GPU inference, use the same Python environment and run

```bash
python3 -m study.experiment03 --config configs/qwen35_4b_exp03.yaml
python3 -m study.experiment03 --report runs/qwen35_4b/experiment03
```

## Follow-up analysis

The [matched order analysis](experiment_03_results.md) traces the next rule after both legal starting IDs appear. In the forced condition, 224 responses emitted the competing start immediately. All 224 followed it with the rule connected to that branch. In 159 the model traversed the entire competing chain, although only six stopped there. This is a property of the generated sequences. It does not show whether the model internally searched both branches.

The tea puzzle illustrates the order effect. Both prompts have the same supplied prefix `[2,`, the same goal and the same rule IDs. Rule 2 goes from tea to beverages. Rule 4 goes from tea to tools. After rule 2, only rule 13 continues from beverages.

| Response ID | Display order | Reconstructed response | Result |
|---|---|---|---|
| e3_0258 | 2 before 4 | `[2, 4, 1, 8, 11]` | Switches to tools and reaches class 252 |
| e3_0000 | 4 before 2 | `[2, 13, 14, 3]` | Reaches the requested class 586 |

Moving the correct rule later simultaneously moves its competitor earlier. A follow-up should hold the correct rule and its continuation fixed, move the competitor across it by exchanging positions with an unrelated rule, and include a matched swap of unrelated rules. Keep numeric IDs attached to their rules. Measure immediate competitor emissions and exact continuations separately. Test on fresh graphs before interpreting a mechanism.

To reproduce the diagnostic tables from tracked replies, prepare the earlier datasets with `python3 -m study.prepare` and `python3 -m study.order`, then run `python3 -m study.experiment03` and `python3 -m study.experiment03_diagnostics`. The last command prints the tables without changing saved runs.
