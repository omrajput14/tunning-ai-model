# Roadmap

Sixteen weeks, one milestone at a time. Tick items off as you go and keep a note of the numbers in `evals/results/`.

## Weeks 1–2: foundations
- [x] Project scaffold, LangGraph loop (reproduce → plan → code → verify)
- [x] File tools, Docker sandbox, JSONL traces, toy eval tasks
- [ ] Get an LLM key working and resolve both toy tasks (`uv run python evals/run_eval.py`)
- [ ] Read the LangGraph and MCP docs; try `devpilot-mcp` from an MCP client
- [ ] Push to GitHub and post your first progress update

## Weeks 3–5: a real agent
- [ ] Add a critic node that reviews the diff before it's accepted
- [ ] Switch the agent from in-process tools to the MCP server
- [ ] Add 10 more toy bugs of different kinds (off-by-one, wrong condition, missing edge case, bad import)
- [ ] Install each repo's own dependencies in the sandbox

## Weeks 6–7: honest measurement
- [ ] Load a 50–100 task subset of SWE-bench Lite into `evals/`
- [ ] Record a baseline resolve rate, cost per task and time per task
- [ ] Add Langfuse (or similar) tracing and a GitHub Action that runs the toy evals

## Weeks 8–10: improve the score
- [ ] Better code search (tree-sitter symbols + embeddings)
- [ ] Self-reflection on failed test output, smarter retries
- [ ] One change at a time, each with its eval result written down (ablation table)

## Weeks 11–13: your own model
- [ ] Collect successful runs from `runs/` into training data
- [ ] Fine-tune Qwen2.5-Coder 3B, then 7B, on Colab (`notebooks/finetune_colab.ipynb`)
- [ ] Route easy steps (bug localization) to your model, hard ones to a frontier API
- [ ] Measure cost saved at equal accuracy

## Weeks 14–15: ship it
- [ ] GitHub App: label an issue `devpilot` and get a pull request back
- [ ] Small dashboard of score, cost and latency per run
- [ ] Two-minute demo video

## Week 16: write-up
- [ ] Blog post: architecture, what failed, ablation tables, final numbers
- [ ] Update the README and your resume line with real figures
