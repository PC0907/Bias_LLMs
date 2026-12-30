# Experiment 04 · Moving the competing rule

In Experiment 03, changing rule order moved both legal starts. Here we hold the correct rule fixed and ask whether moving its competitor changes the first generated step and the complete proof.

## Design

The [configuration](../configs/qwen35_4b_exp04.yaml) retains Qwen3.5-4B, greedy decoding, thinking disabled, a 64-token generation budget and batches of two. Graph seed 410417 creates 48 fresh graphs with the existing vocabulary and template, 24 at each of depths four and six. Each graph has two downstream variants (familiar branch correct or incorrect), each paired with a permuted-word control. The resulting 192 cases each receive 13 layouts, giving 2,496 forced continuations. Matched content pairs share a batch.

All trials supply the correct first ID as an assistant prefix such as `[9,`. No other proof IDs are supplied in the answer. The first generated ID should be rule two of the solution. The two baseline starts are three rule positions apart with room to move in either direction. Their numeric order is balanced within depth. Every intervention retains the original correct proof, IDs and physical lines of all solution rules. Movement exchanges whole rules with off-path rules, keeping their numeric IDs attached. The generator checks the unique solution of every rendered prompt.

| Family | Layouts per case | Change from baseline |
|---|---:|---|
| Baseline | 1 | Original graph with sorted rule IDs |
| Rival before | 2 | Competing rule one or four lines before the supplied rule |
| Rival after | 2 | Competing rule one or four lines after the supplied rule |
| Removed | 1 | Blank the competitor's line and leave its ID absent |
| Unrelated replacement | 5 | Replace only the rival's source with an unrelated noun at baseline and the four movement positions |
| Position control | 2 | Exchange unrelated rules one or four lines either side of the supplied rule, leaving both starting rules fixed |

The unrelated replacement retains the target ID and destination. The source change affects both lexical overlap and applicability as a first step. Removal changes prompt length and leaves an ID gap. Movement breaks ascending ID order. Compare against the matched replacements and position controls before attributing an effect to competition. Distances are rule positions, not token counts.

## Analysis plan

1. **Primary outcome** — Does the first generated ID equal the competitor ID more often after the supplied rule than before it? Compare within each case and average across the two distances. The same ID is tracked in unrelated and removed layouts. Only a live competing rule counts as a branch switch.
2. **Specificity** — Subtract the after-minus-before change in the unrelated replacement from the corresponding change with a live competitor. A positive difference on target ID emission supports sensitivity to the shared source. Reordering alone may still influence outputs.
3. **Proof accuracy** — Apply the same contrasts to exact completion. Report whether a switch continues down the rival path for one more step or the entire chain. A full rival chain may be followed by extra generated IDs and always fails exact scoring.
4. **Secondary checks** — Compare far and near effects, deletion, replacement, unrelated swaps, and the semantic-versus-control gap by alignment and side. Report malformed replies and caps. The primary metrics include all replies, so unparseable sequences cannot earn credit or count as detected switches.

The report gives percentage-point differences and exploratory percentile intervals from 5,000 draws over 16 base categories. All variants stay together within category. The 2,496 rows are repeated measurements. These analyses do not establish an internal mechanism or generalization to new model families.

## Bender

After pulling from GitHub in the project root, run

```bash
mkdir -p logs
bash bender/qwen35_exp04.sh --check && sbatch bender/qwen35_exp04.sh
squeue -u "$USER"
```

The [job](../bender/qwen35_exp04.sh) sources `bender/setup.sh` and uses the existing offline cache. The CPU check regenerates the data and verifies the cached snapshot, template and assistant prefixes. The GPU job reserves one A40 on A40short for up to three hours and writes to `runs/qwen35_4b/experiment04/`. If interrupted, resubmit the same job with unchanged settings, code and hardware to resume. Use a fresh RUN_ROOT for an independent repeat.

After completion, read `report.md` and keep `manifest.json`, `replies.jsonl`, `scored.jsonl` and `summary.json` together. The run is ignored by Git by default. To reproduce the report offline from the raw replies and manifest in the same environment, run

```bash
python3 -m study.experiment04
python3 -m study.experiment04 --report runs/qwen35_4b/experiment04
```
