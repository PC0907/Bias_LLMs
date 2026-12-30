# Experiment 06 · Does familiarity help more when the next rule appears earlier?

## Analysis plan before inference

In Experiment 05, the gain in exact proof accuracy with familiar wording was 8.85 percentage points when the correct continuation N appeared before the supplied start S, and −0.52 points when it appeared after S. We discovered that split after examining the data. A retrospective check of Experiment 04 gave a different pattern. This experiment tests the prediction on fresh graphs and held-out starting words under the same Qwen3.5-4B checkpoint, proof template and greedy decoding. Some category labels recur. This is a within-model replication.

**One primary outcome.** Use only the two shuffled-ID conditions. In each fixed graph, layout and ID assignment, score exact completion of the full JSON proof including the supplied prefix. Let the semantic gain be

```text
gain = (exact_aligned + exact_exception) / 2 − exact_neutral
D    = mean(gain with N before S − gain with N after S)
```

Pair positions with the same absolute N distance, side of R, numeric assignment, graph and word rotation. All have equal weight. The directional prediction is D > 0. Compute the mean within each of 16 disjoint vocabulary blocks, then average the 16 means. Report a two-sided 95% percentile interval from 5,000 resamples of the 16 block means with replacement, using the existing interval function and seed 417. Report block signs, both component gains and D in percentage points. Treat an interval wholly above zero as support for the specified interaction. If it overlaps zero, call the test inconclusive. A positive D by itself need not imply better accuracy than neutral with earlier N. Check the component gains before describing a benefit.

Use all 6,912 prompts once. Keep capped and malformed replies in denominators. A malformed sequence fails exact completion and has no parsed switch. A capped but complete proof uses the same exact-match rule as other outputs. Analyse only the complete run. Resume interrupted tasks without changing model, seed, prompts, manifest or decoding settings. A failed token-length or graph check invalidates the run until the mismatch is resolved. No optional stopping based on scores.

## Matched design

- S is a supplied valid starting edge. The assistant begins with its numeric ID and a comma, such as `[7,`. N is the unique legal continuation. R is a second edge leaving the original start and cannot follow S. A switch means the first generated ID in a parsed response is R.
- There are 16 vocabulary blocks with three intended word–category associations each. All 48 starting words are absent from earlier pilot test and demonstration word lists. The category labels of S and R are fixed within a graph. Change the starting word at all three occurrences to make S familiar (aligned), R familiar (exception) or neither familiar (neutral). The labels are researcher-selected associations, without an independent human familiarity rating.
- Each triple rotates the words through all roles, once per depth. Each word therefore appears equally often in all three conditions at each depth. The neutral word is shared by the two contrasts within a layout. We resample whole vocabulary blocks to retain these dependencies.
- For each rotation and each depth (four or six steps), generate a fresh graph with two paths from the actual source and two from a disconnected source. Each source has one path to the goal. The 96 graphs have 16 or 24 numbered rules. The generator reconstructs both candidate paths from the printed text.
- S stays at a fixed interior slot. Place R two slots before or after S. Independently place N one or four slots before or after S. Moving either displaces only disconnected fillers. This fixes R distance while varying N distance, unlike Experiment 05.
- For each displayed layout use three ID assignments. In the shuffled conditions N has either a lower or higher ID than S. Exchange its ID with a stationary off-path filler, leaving S and R IDs unchanged. S, R and N have equal digit width. Width and whether R is numerically lowest or highest are balanced across graphs at each depth. The positional condition makes every ID equal to its line number, so moving N changes the required ID. It is secondary.
- Each matched bundle includes the three words and both sides of N, with the same prefix and input token count. The preflight checks token counts using the cached tokenizer and chat template. The report checks measured input lengths again.

| Factor | Count |
|---|---:|
| Vocabulary blocks × rotations × depths | 16 × 3 × 2 = 96 graphs |
| R sides × N sides × N distances | 2 × 2 × 2 = 8 placements |
| ID assignments × word roles | 3 × 3 = 9 versions |
| Total | 6,912 prompts |
| Primary shuffled-ID analysis | 4,608 prompts |
| Secondary positional comparison | 2,304 prompts |

**Secondary analyses.** Report switching and normalized P(R) alongside exact accuracy. Compare the semantic interaction across ID schemes, numeric ranks, word roles, depths and distances. For the Experiment 05 order check, average all three word conditions under shuffled IDs. Compute the effect of moving R after S with N later minus its effect with N earlier. This order contrast uses the opposite subtraction direction from the semantic contrast. All secondary intervals are exploratory and unadjusted. The positional comparison changes more than one ID, so a difference alone cannot explain the Experiment 04 discrepancy.

Teacher forcing scores each complete candidate ID with its leading space and trailing comma using the unchanged [Experiment 05 inference code](../study/next_rule.py). P(R) and P(N) are normalized across the printed IDs. Mass records their combined raw probability across all candidates. Greedy generation is separate. This experiment measures behavior and cannot identify the internal computation or establish generality across model families.

## Bender runbook

Use the existing Bender environment and cached snapshot. The [Slurm script](../bender/qwen35_exp06.sh) sources `bender/setup.sh` and uses the [YAML configuration](../configs/qwen35_4b_exp06.yaml). Do not execute setup.sh as an installation script. From the project root on the login node run

```bash
cd ~/Bias_LLMs
git pull --ff-only origin main
mkdir -p logs
bash bender/qwen35_exp06.sh --check && sbatch --exclude=node-02 bender/qwen35_exp06.sh
```

The example excludes the node where earlier jobs reported uncorrectable ECC errors. Omit the exclusion if it has been cleared. The preflight regenerates inputs and checks the cache, template, candidate encodings and lengths on CPU. It does not load model weights. All 1,152 groups must pass. The array requests one A40 at a time in A40short, eight tasks of 864 prompts each, three hours maximum per task. The scheduler may queue later tasks under JobArrayTaskLimit.

Use the array ID printed by sbatch for accounting. Replace 123456 below with that ID.

```bash
squeue --me
sacct -j 123456 -X --format=JobID,State,ExitCode,NodeList,Elapsed
wc -l runs/qwen35_4b/experiment06/part-*.jsonl
tail -n 25 logs/slurm-123456_0.out
tail -n 25 logs/slurm-123456_0.err
```

Each completed batch is saved automatically. After the array finishes, retry just the failed indices. For example, if only indices 2 and 5 failed, run

```bash
sbatch --exclude=node-02 --array=2,5%1 bender/qwen35_exp06.sh
```

The final task merges all eight parts. If every part contains 864 rows and the merge was interrupted, run the command below in a subshell on Bender.

```bash
( source bender/setup.sh && "$PYTHON_BIN" -m study.experiment06 --merge runs/qwen35_4b/experiment06 )
```

Read the final report and check the merged count.

```bash
wc -l runs/qwen35_4b/experiment06/replies.jsonl
cat runs/qwen35_4b/experiment06/report.md
```

Keep `manifest.json`, `replies.jsonl`, `scored.jsonl`, `summary.json` and `report.md` together. The individual parts can remain on Bender. A changed configuration needs a separate output directory via `RUN_ROOT`. To rescore merged replies locally, use `python3 -m study.experiment06` followed by `python3 -m study.experiment06 --report runs/qwen35_4b/experiment06`. Generating from the YAML file requires PyYAML.
