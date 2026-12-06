# Thinking Router

**Learning When to Reason: Lightweight Routing for a Small Language Model**

## Setup

Use Linux x86-64 and one NVIDIA GPU with BF16 support. The reference GPU is an RTX 5090 with 32 GB of memory. The NVIDIA driver must support CUDA 12.8.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. It supplies Python 3.12 when creating the environment below.

```bash
git clone https://github.com/FalconLi/thinking-router.git
cd thinking-router
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -r requirements-gpu.lock
uv pip install --no-deps --no-build-isolation -e .

# Select physical GPU 0. The program will refer to it as cuda:0.
export CUDA_VISIBLE_DEVICES=0

# Optional CPU settings for the numerical computations.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
```

Unpack and verify the included GSM8K questions and fixed splits:

```bash
python -m routing_project.prepare_data --config configs/experiment.yaml
```

Download the pinned model used by the GSM8K study:

```bash
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
```

## Reproduce the GSM8K study

Check model loading, both generation modes, and feature extraction on one question:

```bash
python -u scripts/run_experiments.py --smoke-test
```

Reserve the GPU for the run and execute:

```bash
python -u scripts/run_experiments.py --session session-1
```

The command generates direct and reasoning responses, extracts prompt features, trains validation-selected classifiers, evaluates routing policies, and measures live latency. Use `--stage cached` to run the cached evaluations separately, or `--stage latency --session session-1` to measure latency after policies have been trained. Rerun the same command after an interruption to reuse completed responses and features. Use a new session name when the latency conditions change. Allow several hours for a full run.

The included `datasets/gsm8k.tar.gz` archive contains the questions, fixed splits, and timing subset. Generated questions, responses, features, classifiers, policies, tables, figures, and timing records are written under `data/`, `artifacts/`, and `results/`, all of which are ignored by Git.

## Reproduce the cross-model and cross-dataset study

The generalization study adds the eight model and dataset combinations beyond Qwen3-1.7B on GSM8K. It transfers frozen routers and fits new routers on GSM8K and ARC-Challenge. SVAMP uses the corresponding GSM8K routers. The original Qwen3-1.7B source router uses 2,000 training and 500 validation questions. The command reuses it if available, or trains it automatically from the included inputs.

Download the additional pinned models before preparing the study:

```bash
hf download HuggingFaceTB/SmolLM3-3B --revision a07cc9a04f16550a088caea529712d1d335b0ac1
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
```

All dataset inputs are included under `datasets/`: `gsm8k.tar.gz`, `arc-challenge/` (training, validation, and test parquet files), and `svamp.json`.

Prepare the fixed inputs and per-cell configurations without generating model responses:

```bash
python -u scripts/run_generalization.py --prepare-only
```

Check all three models on one question from each dataset, with a 64-token limit per generation:

```bash
python -u scripts/run_generalization.py --smoke-test
```

Start the full study detached:

```bash
nohup python -u scripts/run_generalization.py > generalization.log 2>&1 &
echo $!
```

The command resumes completed stages after an interruption. It generates fresh responses for every cell, freezes policies before held-out scoring, evaluates transfer and fitted routers, and records live routing latency.

Prepared questions, responses, and features are written to `data/generalization/`, trained classifiers and policies to `artifacts/generalization/`, and configurations, progress, tables, and figures to `results/generalization/`. The completed run is bundled in `results/generalization.tar.gz`.

Check progress with `tail -f generalization.log` or read `results/generalization/status.json`. Run the same command to resume an interrupted study.
