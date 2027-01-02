<h3 align="center">
  <img src="assets/devpilot-wordmark.svg" alt="DevPilot" width="380"><br>
  Autonomous Bug-Fixing Agent with MCP, Docker Sandboxing, and QLoRA Fine-Tuning
</h3>

<p align="center">
  <a href="https://github.com/omrajput14/tunning-ai-model/actions/workflows/ci.yml"><img src="https://github.com/omrajput14/tunning-ai-model/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="docs/EXPERIMENTS.md"><img src="https://img.shields.io/badge/Docs-Experiments%20%26%20Ablations-4285F4" alt="Experiments"></a>
  <a href="notebooks/finetune_colab.ipynb"><img src="https://img.shields.io/badge/Colab-L4%2FT4%20QLoRA-F9AB00?logo=googlecolab&logoColor=white" alt="Colab"></a>
  <img src="https://img.shields.io/badge/Runtime-Apple%20Silicon%20MLX-0F9D58" alt="Apple Silicon MLX">
  <img src="https://img.shields.io/badge/Tests-52%20Passing-34A853" alt="Tests">
</p>

DevPilot is a coding agent that takes a bug report, locates the relevant source files, edits code over Model Context Protocol (MCP), runs tests inside a network-disabled Docker container, reviews its own diff with a critic node, and opens a pull request. Every run saves its patch, multi-turn tool trace, latency, and token counts.

It runs locally on Apple Silicon using `Qwen2.5-Coder-7B-Instruct-4bit` (`mlx_lm.server`) — including QLoRA adapters fine-tuned on Google Colab L4 and converted directly to MLX — or against any OpenAI-compatible API.

<p align="center">
  <a href="assets/devpilot-pipeline.svg">
    <img src="assets/devpilot-pipeline.svg" alt="DevPilot pipeline: online LangGraph loop with Reproduce, Plan, Code over MCP, Verify, Critic, and Experience Reflector; offline Colab L4 QLoRA to Apple Silicon MLX loop." width="100%">
  </a>
</p>

Across a 10-task Python bug suite covering boundary conditions, state mutation, parsing, multi-file billing, package imports, LRU eviction, semver comparison, and rate limiting, harness fixes (real MCP errors, `ast.parse` syntax checks, retry diffs) lifted local `Qwen2.5-Coder-7B` from **40% to 50%** while cutting latency and tokens by ~15%. Fine-tuning on Colab L4 cut validation loss from **0.816 to 0.464** (`LoRA v1`), and single-hunk `coder_edit` SFT (`LoRA v2`) cut 10-task runtime to **606s** (-10% vs. base).

## Dashboard & demo

Run `uv run devpilot dashboard` to open the local telemetry UI (dark/light shadcn/ui theme, interactive SVG charts, 10-task ablation matrix, Colab L4 loss curves, and syntax-highlighted `patch.diff` viewer):

<p align="center">
  <a href="assets/devpilot-dashboard.png">
    <img src="assets/devpilot-dashboard.png" alt="DevPilot Eval and Ablation Dashboard showing KPI cards, resolve rate across 9 runs, Colab L4 validation loss curves, latency, and completion tokens." width="100%">
  </a>
</p>

<p align="center">
  <a href="https://github.com/omrajput14/tunning-ai-model/releases/download/v1.0.0/devpilot-demo.mp4">
    <img src="assets/devpilot-demo.gif" alt="DevPilot demo showing a live devpilot run fixing examples/buggy_stats over MCP and Docker followed by the four dashboard tabs and theme toggle." width="100%">
  </a>
</p>

<p align="center">
  <em>3x-speed walkthrough of <code>devpilot run</code> and the local dashboard — <a href="https://github.com/omrajput14/tunning-ai-model/releases/download/v1.0.0/devpilot-demo.mp4">watch the full 88-second 1440×900 HD recording (.mp4)</a> on <a href="https://github.com/omrajput14/tunning-ai-model/releases/tag/v1.0.0">Release v1.0.0</a>.</em>
</p>

## Contents

- [Dashboard & demo](#dashboard--demo)
- [System components](#system-components)
- [Benchmarks & ablations](#benchmarks--ablations)
- [Install](#install)
- [Usage](#usage)
- [Fine-tuning (Colab L4/T4 to Apple Silicon MLX)](#fine-tuning-colab-l4t4-to-apple-silicon-mlx)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)

## System components

DevPilot splits the agent into six modular layers covering context loading, MCP tool execution, syntax/sandbox safety, diff review, QLoRA fine-tuning, and evaluation telemetry.

<p align="center">
  <a href="assets/devpilot-components.svg">
    <img src="assets/devpilot-components.svg" alt="Six DevPilot components: Context and Localization, MCP Stdio Tool Server, AST Syntax Guard and Docker Sandbox, Critic and Experience Reflector, QLoRA to Apple Silicon MLX, and Evals, GitHub PR CLI and Dashboard." width="100%">
  </a>
</p>

## Benchmarks & ablations

All 10-task runs below used `Qwen2.5-Coder-7B-Instruct-4bit` on an Apple M4 (16 GB RAM) with MCP stdio, Docker sandbox, and the Critic node enabled. Full per-task breakdowns, failure traces, and training tables are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

<p align="center">
  <a href="assets/devpilot-ablation-chart.svg">
    <img src="assets/devpilot-ablation-chart.svg" alt="Left: 10-task resolve rate and runtime across PR #5, PR #6, LoRA v1, LoRA v2, and LoRA v3. Right: Colab L4 validation loss curves over 300 steps." width="100%">
  </a>
</p>

| Run | Resolved | Total Time | Prompt / Completion Tokens | Colab Eval Loss |
|---|---:|---:|---:|---:|
| PR #5: 10-task baseline (Base Qwen 7B) | 4/10 (40%) | 796.82s | 128,590 / 9,274 | — |
| PR #6: + Syntax guard, clean MCP errors, retry diff | **5/10 (50%)** | 674.41s | 110,768 / 7,619 | — |
| LoRA v1: Planner + Critic SFT (732 train) | **5/10 (50%)** | 888.02s | 133,695 / 9,253 | 0.816 → **0.464** |
| LoRA v2: + 170 `coder_edit` SFT (1,053 train) | 4/10 (40%) | **606.07s** | **104,304 / 6,834** | 0.770 → 0.478 |
| LoRA v3: + 155 multi-turn recovery SFT (1,064 train) | 4/10 (40%) | 831.97s | 150,760 / 10,240 | 0.759 → 0.478 |

## Install

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and Docker Desktop (optional; pass `--no-docker` to run tests directly on your machine).

```bash
uv sync
cp .env.example .env
```

To serve `Qwen2.5-Coder-7B-Instruct-4bit` locally on Apple Silicon:

```bash
uv tool install --python 3.12 mlx-lm
mlx_lm.server --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --port 8080 --max-tokens 2048
```

## Usage

Fix a bug in a local repository:

```bash
uv run devpilot run --repo examples/buggy_stats \
  --issue "mean([1, 2, 3]) returns 3.0 instead of 2, and mean([5]) crashes"
```

Fix a GitHub issue and open a pull request (add `--dry-run` to test locally without pushing):

```bash
uv run devpilot fix-issue --repo owner/repo --issue 42 --dry-run
```

Launch or export the Eval & Ablation Dashboard:

```bash
uv run devpilot dashboard                     # http://127.0.0.1:8765
uv run devpilot dashboard --export report.html
```

Run the 10-task benchmark or filter to one task/category:

```bash
uv run python evals/run_eval.py
uv run python evals/run_eval.py --task lru
```

Fetch a 50-task subset of SWE-bench Lite and export predictions JSONL for `swebench.harness.run_evaluation`:

```bash
uv run python evals/swebench_lite.py fetch --limit 50 --out evals/swebench_lite_50.json
uv run python evals/swebench_lite.py run --dataset evals/swebench_lite_50.json --limit 5
```

Run the full test suite (uses a scripted fake LLM, no API key needed):

```bash
uv run pytest -v
```

## Fine-tuning (Colab L4/T4 to Apple Silicon MLX)

1. Build a leakage-checked dataset from resolved local runs and `princeton-nlp/SWE-bench` (`train` split):

   ```bash
   # Single-turn Planner + Coder + Critic (v2)
   uv run python scripts/build_dataset.py --swebench-limit 500 --runs-dir runs --out-dir data

   # Multi-turn edit-and-verify + error-recovery trajectories (v3, optional --teacher)
   uv run python scripts/collect_multiturn_traces.py --swebench-limit 500 --sync-drive
   ```

2. Upload `data/train.jsonl` and `data/valid.jsonl` to `MyDrive/devpilot/data/`, open [notebooks/finetune_colab.ipynb](notebooks/finetune_colab.ipynb) on a Colab L4 or T4 GPU (auto-detects `bf16`/`fp16`), and run cells 1–6.

3. Convert the 154 MB Hugging Face PEFT adapter directly to a 77 MB fp16 MLX adapter on your Mac (no 15 GB merged weight download needed):

   ```bash
   ~/.local/share/uv/tools/mlx-lm/bin/python scripts/convert_peft_to_mlx.py \
     --peft-dir "/path/to/My Drive/devpilot/adapter" --out-dir adapters/devpilot-qwen-7b
   mlx_lm.server --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
     --adapter-path adapters/devpilot-qwen-7b --port 8080 --max-tokens 2048
   ```

## Project layout

```
assets/               wordmark, architecture diagrams, ablation chart, dashboard screenshot
src/devpilot/
  agent/graph.py      LangGraph state machine (reproduce -> plan -> code -> verify -> critic)
  agent/prompts.py    planner, coder, and critic prompts
  agent/reflector.py  Harness2-inspired experience reflector and persistent lesson store
  tools/repo.py       file tools, AST syntax validation, git snapshot/diff
  tools/sandbox.py    Docker / local test runner
  tools/mcp_client.py persistent MCP stdio client
  mcp_server.py       MCP server exposing all 6 tools
  llm.py              OpenAI-compatible client, fallback tool-call parser, traces
  runner.py           solve(): one issue end to end, multi-turn conversation logging
  github.py           GitHub issue-to-PR automation (`devpilot fix-issue`)
  dashboard.py        shadcn/ui-styled HTML/SVG telemetry dashboard (`devpilot dashboard`)
  cli.py              CLI entry point
evals/                10-task suite, SWE-bench Lite loader, committed benchmark history
examples/             10 buggy repos covering distinct failure categories
scripts/              dataset builders, PEFT-to-MLX converter, notebook generator
notebooks/            Colab L4/T4 QLoRA fine-tuning notebook
docs/                 experiment log and GitHub Actions auto-fix workflow template
```

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full 16-week checklist and upcoming experiments (multi-turn teacher traces and hybrid local/API model routing).
