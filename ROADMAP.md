# Roadmap

Sixteen weeks, one milestone at a time. Tick items off as you go and keep a note of the numbers in `evals/results/`.

## Weeks 1–2: foundations
- [x] Project scaffold, LangGraph loop (reproduce → plan → code → verify)
- [x] File tools, Docker sandbox, JSONL traces, toy eval tasks
- [x] Get an LLM key working and resolve both toy tasks (`uv run python evals/run_eval.py`)
- [x] Read the LangGraph and MCP docs; try `devpilot-mcp` from an MCP client
- [x] Push to GitHub and post your first progress update

## Weeks 3–5: a real agent
- [x] Add a critic node that reviews the diff before it's accepted
- [x] Switch the agent from in-process tools to the MCP server
- [x] Add 10 more toy bugs of different kinds (off-by-one, wrong condition, missing edge case, bad import)
- [ ] Install each repo's own dependencies in the sandbox

## Weeks 6–7: honest measurement
- [x] Load a 50–100 task subset of SWE-bench Lite into `evals/`
- [x] Record a baseline resolve rate, cost per task and time per task
- [x] Add a GitHub Action that runs the test suite on every push and PR
- [ ] Add Langfuse (or similar) tracing

## Weeks 8–10: improve the score
- [ ] Better code search (tree-sitter symbols + embeddings)
- [ ] Self-reflection on failed test output, smarter retries
- [ ] One change at a time, each with its eval result written down (ablation table)

## Weeks 11–13: your own model
- [x] Collect successful runs from `runs/` into training data
- [x] Fine-tune Qwen2.5-Coder 7B on Colab (`notebooks/finetune_colab.ipynb`) and convert PEFT adapter to MLX (`scripts/convert_peft_to_mlx.py`)
- [x] Run LoRA v2 with Coder tool-call trajectories and benchmark Base vs. LoRA v1 vs. LoRA v2
- [ ] Collect multi-turn teacher trajectories for LoRA v3 and route easy steps to local model

## Weeks 14–15: ship it
- [x] GitHub issue-to-PR CLI (`devpilot fix-issue`) + auto-fix workflow template (`docs/github-app-workflow.yml`)
- [x] Dashboard of score, latency, tokens, and Colab loss curves (`devpilot dashboard`)
- [ ] Two-minute demo video

## Week 16: write-up
- [x] Experiment log: architecture, what failed, ablation tables, final numbers (`docs/EXPERIMENTS.md`)
- [x] Update the README with real figures
