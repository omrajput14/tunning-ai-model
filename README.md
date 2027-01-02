# DevPilot

[![CI](https://github.com/omrajput14/tunning-ai-model/actions/workflows/ci.yml/badge.svg)](https://github.com/omrajput14/tunning-ai-model/actions/workflows/ci.yml)

DevPilot is an autonomous coding agent that reads a bug report, localizes the relevant files, edits code through an MCP server, verifies fixes in an isolated Docker sandbox, reviews its own diff with a critic node, and opens a pull request. Every run logs its patch, tool trace, latency, and token counts.

It runs locally on Apple Silicon with `Qwen2.5-Coder-7B-Instruct-4bit` (`mlx_lm.server`) — including QLoRA adapters fine-tuned on Google Colab — or against any OpenAI-compatible API.

## Architecture

```mermaid
flowchart LR
    A[Issue] --> R[Reproduce: Docker pytest]
    R --> P[Plan: localize files]
    P --> C[Code: MCP stdio tools]
    C --> V[Verify: Docker pytest]
    V -- failing & retries left --> C
    V -- passing --> K[Critic: review git diff]
    K -- rejected & retries left --> C
    K -- approved or out of retries --> F[Save patch + result / Open PR]
```

The coder interacts with the repository over MCP stdio (`devpilot-mcp`) using six tools: `list_files`, `read_file`, `search_code`, `replace_in_file`, `write_file`, and `run_tests`. Python edits are validated with `ast.parse` before writing so broken indentation never corrupts a file.

## Benchmark & ablation summary

Measured on a 10-task Python bug suite (`evals/tasks.json`) using `Qwen2.5-Coder-7B-Instruct-4bit` on an Apple M4 (16 GB) with MCP + Docker + Critic enabled. Full tables and Colab L4 loss curves are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

| Run | Resolved | Total Time | Prompt / Completion Tokens | Colab Eval Loss |
|---|---:|---:|---:|---:|
| PR #5: 10-task baseline (Base Qwen 7B) | 4/10 (40%) | 796.82s | 128,590 / 9,274 | — |
| PR #6: + Syntax guard, clean MCP errors, retry diff | **5/10 (50%)** | 674.41s | 110,768 / 7,619 | — |
| LoRA v1: Planner + Critic SFT (732 train) | **5/10 (50%)** | 888.02s | 133,695 / 9,253 | 0.816 → **0.464** |
| LoRA v2: + 170 `coder_edit` SFT (1,053 train) | 4/10 (40%) | **606.07s** | **104,304 / 6,834** | 0.770 → 0.478 |
| LoRA v3: + 155 multi-turn recovery SFT (1,064 train) | 4/10 (40%) | 831.97s | 150,760 / 10,240 | 0.759 → 0.478 |

## Setup

You need [uv](https://docs.astral.sh/uv/) and Docker Desktop (optional; pass `--no-docker` to run tests locally).

```bash
uv sync
cp .env.example .env
```

To run locally on Apple Silicon with `mlx-lm`:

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

Fix a real GitHub issue and open a pull request (pass `--dry-run` to verify locally without pushing):

```bash
uv run devpilot fix-issue --repo owner/repo --issue 42 --dry-run
```

Launch the interactive Eval & Ablation Dashboard (reads `evals/benchmark_history.json` plus any local `evals/results/*.json`):

```bash
uv run devpilot dashboard                     # http://127.0.0.1:8765
uv run devpilot dashboard --export report.html
```

Run the 10-task benchmark or filter by task/category:

```bash
uv run python evals/run_eval.py
uv run python evals/run_eval.py --task lru
```

Fetch a 50-task slice of SWE-bench Lite and export predictions JSONL for `swebench.harness.run_evaluation`:

```bash
uv run python evals/swebench_lite.py fetch --limit 50 --out evals/swebench_lite_50.json
uv run python evals/swebench_lite.py run --dataset evals/swebench_lite_50.json --limit 5
```

Run the unit, MCP, Docker sandbox, and fixture tests (uses a scripted fake model, no API key needed):

```bash
uv run pytest -v
```

## Fine-tuning (Colab L4/T4 → Apple Silicon MLX)

1. Build a leakage-checked training and validation split from resolved local runs plus `princeton-nlp/SWE-bench` (`train` split):

   ```bash
   uv run python scripts/build_dataset.py --swebench-limit 500 --runs-dir runs --out-dir data
   ```

2. Upload `data/train.jsonl` and `data/valid.jsonl` to `MyDrive/devpilot/data/`, then run `notebooks/finetune_colab.ipynb` on a Colab L4 or T4 GPU (auto-detects `bf16`/`fp16`).

3. Convert the 154 MB Hugging Face PEFT adapter directly to a 77 MB MLX adapter on your Mac (no 15 GB merged weight download needed):

   ```bash
   ~/.local/share/uv/tools/mlx-lm/bin/python scripts/convert_peft_to_mlx.py \
     --peft-dir "/path/to/My Drive/devpilot/adapter" --out-dir adapters/devpilot-qwen-7b
   mlx_lm.server --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
     --adapter-path adapters/devpilot-qwen-7b --port 8080 --max-tokens 2048
   ```

## Project layout

```
src/devpilot/
  agent/graph.py      LangGraph state machine (reproduce -> plan -> code -> verify -> critic)
  agent/prompts.py    planner, coder, and critic prompts
  tools/repo.py       file tools, AST syntax validation, git snapshot/diff
  tools/sandbox.py    Docker / local test runner
  tools/mcp_client.py persistent MCP stdio client
  mcp_server.py       MCP server exposing all 6 tools
  llm.py              OpenAI-compatible client, fallback tool-call parser, traces
  runner.py           solve(): one issue, end to end
  github.py           GitHub issue-to-PR automation (`devpilot fix-issue`)
  dashboard.py        HTML/SVG eval & ablation dashboard (`devpilot dashboard`)
  cli.py              CLI entry point
evals/                10-task suite, SWE-bench Lite loader, benchmark history
examples/             10 buggy repos covering distinct failure categories
scripts/              dataset builder, PEFT-to-MLX converter, notebook generator
notebooks/            Colab L4/T4 QLoRA fine-tuning notebook
docs/                 experiment log and GitHub Actions auto-fix workflow template
```
