# Running on Bender

## Qwen3.5-4B smoke test on A40short

From the repository root, create the log directory before Slurm opens the job logs.

```bash
mkdir -p logs
sbatch bender/qwen35_smoke.sh
squeue -u "$USER"
```

The job sources `bender/setup.sh` to load Python 3.12.3 and CUDA 12.4.0. It activates the first compatible environment from `~/nlp_lab`, `~/nlp_lab_g4`, `~/nlp_lab_a100` and `.venv`, falling back to the available Python 3. To choose an interpreter, export `PYTHON_BIN` with its absolute path before submission. Direct execution of `bash bender/setup.sh` runs the separate Qwen2.5 installer described below.

The job prepares missing data and passes `configs/qwen35_4b_smoke.yaml` to `study.run`. That YAML selects the cached Qwen3.5-4B checkpoint, disables thinking, and sets the batch size, output limit and seed. To check the environment, prompts and offline cache before submission, run `bash bender/qwen35_smoke.sh --check`.

The job requests one GPU for 30 minutes, eight CPU cores and 32 GB of host RAM. See [Bonn's Running Jobs guide](https://wiki.hpc.uni-bonn.de/running_jobs).

Inspect `logs/slurm-<jobid>.out`, `logs/slurm-<jobid>.err` and `runs/qwen35_4b/smoke/report.md`. Expect 24 replies.

## Qwen2.5-7B setup and runs

The [University of Bonn system page](https://www.hpc.uni-bonn.de/en/systems/bender) lists Rocky Linux, Slurm, 48 GB A40s and 80 GB A100s. The older `run.sbatch` script requests one generic GPU, four CPUs, 48 GB host RAM and two hours.

## 1. Put the project in shared storage

Use a project location visible to the login and compute nodes with room for the Python environment, the roughly 15 GB model and caches. For the initial setup, copy `Bias_LLMs-bender.zip` to an empty shared directory, run `unzip Bias_LLMs-bender.zip` and enter `Bias_LLMs/`. The archive is a snapshot. After edits, transfer the current project files, excluding local virtual environments and caches. For example, from the local repository using an existing SSH alias and a new remote directory, substitute the alias and path in the following command.

```bash
rsync -av --exclude=__pycache__ --exclude=.DS_Store .gitignore README.md requirements.txt pilot.py pilot_data study tests configs docs bender YOUR_ALIAS:YOUR_SHARED_PATH/Bias_LLMs/
```

On Bender, work from the transferred project root. Check the [local HPC wiki](https://wiki.hpc.uni-bonn.de/) and inspect the available resources.

```bash
python3 --version
sinfo -o '%P %a %l %G'
module avail
```

Use an available Python 3.10–3.13 environment, preferably 3.11 or 3.12. If a module provides that interpreter, load the same module before setup and job submission.

## 2. Prepare once on an internet-enabled host

Use a host permitted for software installation and downloading, with access to the shared directory. Model inference belongs on a compute node. The default cache is `.cache/huggingface` under the project. To use a different shared location, export the same absolute `HF_HOME` before fetching and before submitting jobs.

```bash
bash bender/setup.sh
bash bender/fetch.sh
```

Setup creates `.venv`, installs [PyTorch 2.8.0 for CUDA 12.6](https://pytorch.org/get-started/previous-versions/) and the pinned inference dependencies, audits the dataset and writes `build/environment.txt`. The wheel is a starting choice pending verification of the Bender driver. Use the site's supported CUDA wheel instead if required. Fetch downloads the [pinned Qwen2.5-7B-Instruct snapshot](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/4709f6c0771f0185a675b046268cdc1d1f2c74ce) to the cache. This step requires network access. No model server or commercial API is used.

If you use an existing compatible environment, set `PYTHON_BIN` to its absolute Python path, run `"$PYTHON_BIN" -m study.prepare`, then run the fetch script. Inference is offline. Never put access tokens in a job file.

## 3. Check scheduling, then submit a smoke job

Run every submission command from the project root. For the generic job below, pass your chosen partition before the script filename, for example `--partition=A40short`. The [Slurm sbatch manual](https://slurm.schedmd.com/sbatch.html) documents submission options.

```bash
sbatch --test-only --time=00:20:00 bender/run.sbatch smoke
sbatch --time=00:20:00 bender/run.sbatch smoke
squeue -u "$USER"
```

The first command checks scheduling without submitting a job. After the real job finishes, read `slurm-<jobid>.out` and `runs/qwen7b/smoke/report.md`. Check that 24 replies arrived, inspect raw examples, and investigate malformed or capped replies. Do not select a model based on smoke accuracy. The two example puzzles are too small for conclusions.

## 4. Run the pilot and baseline

Submit sequentially if your allocation permits just one GPU. Each command requests one job.

```bash
sbatch bender/run.sbatch pilot
sbatch bender/run.sbatch zero
```

Each completed job generates its own report. After both finish, combine them on CPU.

```bash
.venv/bin/python -m study.report --data build/pilot --out runs/qwen7b/pilot --zero runs/qwen7b/zero
```

Read `runs/qwen7b/pilot/combined-report.md`. The combined report checks model settings and software compatibility. Compare hardware in the two manifests, since GPU differences can affect greedy decisions. Preserve the job logs and `build/environment.txt` with the results.

## Resuming or changing a run

- Resubmit the same command after interruption. Completed batches are saved by atomic replacement. One writer holds a lock per run directory. Resumption requires an identical signature, including GPU model, code hash and software versions. Request the same GPU type if the scheduler changes it.
- For a new model or batch size, copy the config, edit it and export `CONFIG=configs/your_config.json` and `RUN_ROOT=runs/your_run` before fetching and submitting. Use a fresh output directory for changed settings. A smaller batch is the first adjustment for GPU memory errors.
- New checkpoints need a full revision SHA, a chat template, compatible safetensors weights and support in the installed Transformers version. Inspect any model-specific thinking mode before comparing it against the direct proof protocol. The runner follows the [Transformers chat template interface](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating).
