# When does a familiar association help a model construct a proof?

A model can get more answers right by betting on familiar associations. Can it learn when those associations tend to help **and still solve the exceptions**?

This repository contains an exploratory experiment, an offline data audit, a one-GPU inference runner and paired analysis. The [Qwen3.5-4B pilot analysis and next experiment](docs/experiment_01.md) examine why the first listed rule dominates the model’s choices.

**Start here** · [Bender runbook](bender/README.md) · [Experimental protocol and related work](docs/protocol.md) · [Research decisions](docs/roadmap.md)

## Experiment 05 · When does familiar wording help?

With the correct first step supplied, Qwen3.5-4B often switched to a competing path when both the competitor and the correct continuation appeared later in the list. The planned order interaction appeared in 47 of 48 graphs. In an exploratory comparison, familiar wording yielded 34 more exact proofs when the continuation appeared earlier and two fewer when it appeared later. Experiment 04 gave a different pattern under a different layout design.

Read the [research note and figures](docs/experiment_05_research_note.md), [design](docs/experiment_05.md) and [matched results](docs/experiment_05_results.md). Reproduce the audit with `python3 -m study.experiment05_diagnostics` from the repository root. Add `--figures` if Matplotlib is available.

## Experiment 02 · Does familiarity help after the first step?

Across 384 matched comparisons, Qwen completed 86 proofs with a familiar association and 74 with a permuted starting word. Ten of those 12 net additional proofs came from comparisons where only one response started correctly. When both started correctly, the scores were 71 and 69 out of 167. The [matched results](docs/experiment_02_results.md) include exploratory intervals and checks for truncation and extra rule IDs.

One example illustrates the trade-off. In a puzzle about bees, rule 7 leads to reptiles and rule 16 to insects. The control replaces *bees* with *tennis*. Both versions have the same valid proof for each row below.

| Which branch reaches the goal? | Correct proof | Semantic output | Control output |
|---|---|---|---|
| Insects | `[16, 2, 8, 9]` | o0235 · `[16, 2, 8, 9]` | o0372 · `[7, 16, 2, 8, 9]` |
| Reptiles | `[7, 10, 8, 9]` | o0187 · `[16, 2, 4, 12, 15, 14, 13, 3]` | o0091 · `[7, 10, 8, 9]` |

After the downstream swap, the semantic response still starts with rule 16. The control starts with rule 7 in both cases. This example shows why choosing a familiar branch and adapting to the goal need separate tests.

To reproduce the analysis from the tracked replies, run `python3 -m study.prepare`, `python3 -m study.order` and `python3 -m study.order_diagnostics` from the repository root. No GPU is required.

## Local check

Run from this directory with Python 3.10–3.13. The data checks and scoring use only the standard library. The optional generation test runs locally if PyTorch and Transformers are available. It constructs a tiny random model and never downloads weights.

```bash
python3 -m study.prepare
HF_HUB_OFFLINE=1 python3 -m unittest discover -s tests -v
```

The audit solves every rendered puzzle, verifies the demonstrations, and writes separate prompts and keys under `build/`. The original files in `pilot_data/` stay unchanged. The pilot can also be regenerated with `python3 pilot.py fresh_directory` using Python 3.13.

| Stage | Prompts | Design | Purpose |
|---|---:|---|---|
| smoke | 24 | Two base puzzles across all conditions | Test formatting, memory, runtime and output limits |
| pilot | 576 | 48 puzzles × 3 demonstration histories × 2 content conditions × 2 paths | Measure changes in preference and proof success |
| zero | 192 | The same 48 puzzles × 2 content conditions × 2 paths with no demonstrations | Estimate unaided performance |

The smoke prompts are a subset of the pilot. Exclude them from separate statistical counts. Pilot and zero together give 768 responses per model across 48 base puzzles.

## What gets measured

For each puzzle, two rules are legal first steps. In the semantic condition, one is familiar, for example *robins → birds*. In one version this leads to the goal. A swap of two downstream destinations makes the other branch correct in the second version. The permuted control changes the starting word. Both branches then lack an intended real-world match.

- **Preference** measures how often the model outputs the designated first rule. The change between 6/8 and 2/8 helpful demonstrations is adjusted by the same change in the permuted control.
- **Paired success** requires exact proofs on both versions. A model always choosing the same first branch fails this test even if it completes every favorable proof.
- **Exception cost** tracks proof accuracy when the familiar rule leads away from the goal.
- **Failure modes** separate malformed replies, illegal first rules, wrong branches and errors after a correct first rule.

Reported rates include malformed replies in the denominator. The scored first rule is an output, not a record of the model's internal search. The [research plan](docs/roadmap.md) explains how to interpret differences.

## Files and outputs

| Path | Contents |
|---|---|
| `pilot.py`, `pilot_data/` | Original generator, scorer and frozen data |
| `study/prepare.py` | Independent graph solver and dataset checks |
| `configs/qwen7b.json` | Starter checkpoint revision, seed, generation budget and batch size |
| `study/run.py` | Offline greedy generation, token counts, manifest and atomic resume |
| `study/report.py` | Scoring, paired contrasts and descriptive uncertainty intervals |
| `bender/` | Environment setup, model staging and Slurm job |
| `tests/` | Offline data, scoring and inference checks |

After a run, inspect `runs/qwen7b/<stage>/report.md`, `summary.json`, `scored.jsonl` and the original `replies.jsonl`. The manifest records the exact model revision, dataset hashes, runtime, GPU, library versions and runner hash. Keep these together. The first Qwen3.5-4B results are tracked in `runs/qwen35_4b/`. Git ignores new run directories, caches and generated datasets by default.

For existing replies in the original format, use `python3 pilot.py pilot_data --replies replies.jsonl`. The new report command expects the run manifest as well.
