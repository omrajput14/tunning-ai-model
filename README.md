# DevPilot

DevPilot is a coding agent that takes a bug report, finds the cause in the repository, edits the code, and keeps going until the tests pass. Tests run in a Docker container with no network access, and every run saves its patch, a trace of each model call, and token counts.

It's built with [LangGraph](https://langchain-ai.github.io/langgraph/) and works with any OpenAI-compatible model: Gemini, OpenAI, Ollama on your laptop, or your own fine-tuned model.

## How it works

```mermaid
flowchart LR
    A[Issue] --> R[Reproduce: run tests]
    R --> P[Plan: locate the bug]
    P --> C[Code: read, edit, run tests]
    C --> V[Verify: run tests]
    V -- still failing --> C
    V -- passing or out of attempts --> F[Save patch + result]
```

The coder step calls these tools: `list_files`, `read_file`, `search_code`, `replace_in_file`, `write_file` and `run_tests`. The same tools are also available as an [MCP](https://modelcontextprotocol.io) server (`devpilot-mcp`), so other agents and editors can use them.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Docker Desktop. Docker is optional, but without it tests run directly on your machine.

```bash
cd devpilot
uv sync
cp .env.example .env    # then pick a model in .env
```

If you use Ollama, install it and pull a model first:

```bash
ollama pull qwen2.5-coder:7b
```

Small local models are hit-and-miss at tool calling. If the agent loops or ignores the tools, try a hosted model such as Gemini (option A in `.env.example`).

## Usage

Fix one of the example bugs:

```bash
uv run devpilot run --repo examples/buggy_stats \
  --issue "mean([1, 2, 3]) returns 3.0 instead of 2, and mean([5]) crashes"
```

Each run creates `runs/<timestamp>/` containing:

| File | Contents |
|---|---|
| `patch.diff` | The change the agent made |
| `result.json` | Status, attempts, time, token usage, the plan and a summary |
| `trace.jsonl` | Every model call with its tool calls |
| `repo/` | The working copy the agent edited (your original is never touched) |

Run the evals over every task in `evals/tasks.json`:

```bash
uv run python evals/run_eval.py
```

Fetch a 50-task slice of SWE-bench Lite and export predictions JSONL for the official harness:

```bash
uv run python evals/swebench_lite.py fetch --limit 50 --out evals/swebench_lite_50.json
uv run python evals/swebench_lite.py run --dataset evals/swebench_lite_50.json --limit 5
```

Run the unit tests (they use a scripted fake model, so no API key is needed):

```bash
uv run pytest
```

## Fine-tuning

Build a leakage-checked training and validation split from your resolved local runs plus `princeton-nlp/SWE-bench` (`train` split):

```bash
uv run python scripts/build_dataset.py --swebench-limit 400 --runs-dir runs --out-dir data
```

Upload `data/train.jsonl` and `data/valid.jsonl` to `MyDrive/devpilot/data/`, then run `notebooks/finetune_colab.ipynb` on a free Colab T4. `data/sample_train.jsonl` shows the chat format. To edit the notebook, change `scripts/make_notebook.py` and run `python scripts/make_notebook.py` to regenerate it.

## Project layout

```
src/devpilot/
  agent/graph.py      LangGraph state machine
  agent/prompts.py    planner and coder prompts
  tools/repo.py       file tools, git snapshot and diff
  tools/sandbox.py    Docker / local test runner
  tools/registry.py   tool schemas and dispatcher
  llm.py              OpenAI-compatible client, token counts, traces
  runner.py           solve(): one issue, end to end
  mcp_server.py       the tools as an MCP server
  cli.py              `devpilot run`
evals/                tasks and the eval runner
examples/             small buggy repos for testing
sandbox/Dockerfile    test container image
notebooks/            Colab fine-tuning notebook
```

## Status

This is week 1 of a 16-week plan. See [ROADMAP.md](ROADMAP.md) for what comes next: a critic agent, SWE-bench Lite evals, a fine-tuned model, and a GitHub App.
