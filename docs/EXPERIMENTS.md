# DevPilot Experiments & Ablation Log

This document records every measured change made to DevPilot using local `Qwen2.5-Coder-7B-Instruct-4bit` on an Apple M4 (16 GB RAM) via `mlx_lm.server`, with QLoRA fine-tuning run on a Google Colab L4 GPU.

## 1. Starter benchmark (2 tasks: `stats-mean-off-by-one`, `slugify-uppercase`)

| Milestone | Resolved | Total Time | Prompt / Completion Tokens | Key Change |
|---|---:|---:|---:|---|
| PR #1: Base Qwen 7B + fallback parser | 1/2 (50%) | 56.04s | 14,058 / 717 | Added `max_tokens=2048` and JSON/XML fallback tool-call parser |
| PR #2: File localization + retry history | 2/2 (100%) | 49.01s | 9,326 / 587 | Passed localized file contents up front and tracked prior attempts |
| PR #3: + Critic node | 2/2 (100%) | 41.52s | 8,655 / 544 | Added post-test diff review (`APPROVE` / `REJECT`) |
| PR #4: + MCP stdio client | 2/2 (100%) | 62.90s | 8,673 / 587 | Moved all 6 repository/test tools to MCP over stdio |

Why PR #2 fixed `slugify-uppercase`: in PR #1, pytest's failure output for `slugify` only showed the test file, not `slugify.py`, so Qwen guessed code without calling `read_file` first. Injecting files named by the planner into the coder prompt resolved `slugify-uppercase` in 1 attempt and cut prompt tokens by 34%.

## 2. 10-task benchmark: harness engineering vs. QLoRA fine-tuning

We expanded `evals/tasks.json` to 10 distinct bug categories (boundary conditions, mutable defaults, CSV parsing, multi-file billing, broken package imports, LRU eviction, semver comparison, and sliding-window rate limiting). All runs below used MCP stdio + Docker sandbox + Critic.

| Run | Resolved | Total Time | Prompt / Completion Tokens | Notes |
|---|---:|---:|---:|---|
| PR #5: 10-task baseline (Base Qwen 7B) | 4/10 (40%) | 796.82s | 128,590 / 9,274 | MCP masked tool exceptions; multi-line `replace_in_file` broke indentation |
| PR #6: + Syntax guard, clean MCP errors, retry diff | **5/10 (50%)** | 674.41s | 110,768 / 7,619 | Added `ast.parse` syntax guard, indent preservation, real MCP errors, retry git diff |
| LoRA v1: Planner + Critic SFT (732 train) | **5/10 (50%)** | 888.02s | 133,695 / 9,253 | Unlocked `cart-mutable-default`; cut `lru-eviction-order` from 67.8s to 37.2s |
| LoRA v2: + 170 single-hunk `coder_edit` SFT (1,053 train) | 4/10 (40%) | **606.07s** | **104,304 / 6,834** | Fastest run (-10% latency vs. base) and lowest token usage (-10% completion tokens) |
| LoRA v3: + 155 synthetic multi-turn & recovery SFT (1,064 train) | 4/10 (40%) | 831.97s | 150,760 / 10,240 | Re-unlocked `cart-mutable-default` (85s); showed template multi-turn data hits a ceiling without real teacher traces |

### Per-task outcomes across the four 10-task runs

| Task | Category | PR #5 Base | PR #6 Base | LoRA v1 | LoRA v2 |
|---|---|---|---|---|---|
| `stats-mean-off-by-one` | `off-by-one` | PASS (23s) | PASS (35s) | PASS (28s) | PASS (27s) |
| `slugify-uppercase` | `string-handling` | PASS (19s) | PASS (20s) | PASS (22s) | PASS (18s) |
| `paginate-boundary` | `boundary-condition` | FAIL | PASS (48s) | FAIL | FAIL |
| `cart-mutable-default` | `state-mutation` | FAIL | FAIL | PASS (80s) | FAIL |
| `csv-quoted-commas` | `parsing` | FAIL | FAIL | FAIL | FAIL |
| `invoice-multifile-tax` | `multi-file` | PASS (32s) | PASS (34s) | PASS (30s) | PASS (30s) |
| `config-bad-import` | `import-error` | PASS (79s) | FAIL | FAIL | FAIL |
| `lru-eviction-order` | `data-structure` | FAIL | PASS (68s) | PASS (37s) | PASS (38s) |
| `semver-compare` | `edge-case` | FAIL | FAIL | FAIL | FAIL |
| `rate-limiter-window` | `logic-multifile` | FAIL | FAIL | FAIL | FAIL |

## 3. Colab L4 QLoRA training curves

Both runs used `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit` (`r=16`, `lora_alpha=16`, `adamw_8bit`, effective batch size 8, 300 steps, `MAX_SEQ_LEN=2048`, `bf16=True` on L4, 40.37M trainable params = 0.53%). Training data was built from `princeton-nlp/SWE-bench` (`train` split, leakage-checked against `SWE-bench_Lite`) plus resolved local runs.

| Step | LoRA v1 Train | LoRA v1 Eval | LoRA v2 Train | LoRA v2 Eval | LoRA v3 Train | LoRA v3 Eval |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.747 | — | 1.745 | — | 1.778 | — |
| 50 | 0.778 | 0.816 | 0.793 | 0.770 | 0.808 | 0.759 |
| 100 | 0.708 | 0.726 | 0.706 | 0.686 | 0.718 | 0.680 |
| 150 | 0.567 | 0.638 | 0.541 | 0.620 | 0.610 | 0.612 |
| 200 | 0.408 | 0.558 | 0.516 | 0.565 | 0.493 | 0.562 |
| 250 | 0.324 | 0.497 | 0.450 | 0.502 | 0.451 | 0.502 |
| 300 | **0.247** | **0.464** | **0.395** | **0.478** | **0.338** | **0.478** |

After training on Colab, `scripts/convert_peft_to_mlx.py` converted the 154 MB Hugging Face PEFT adapter directly to a 77 MB fp16 MLX adapter (`adapters.safetensors`, 392 transposed tensors, `scale = alpha / r = 1.0`) in ~2 seconds, avoiding a 15 GB merged weight download.

## 4. What failed and what comes next

1. **Harness fixes beat naive SFT on small models.** Catching two concrete tool bugs in PR #5 traces (MCP masking `ValueError` messages and `replace_in_file` breaking indentation on multi-line inserts) moved resolve rate from 40% to 50% while cutting latency and tokens by ~15%.
2. **Single-hunk SFT improves conciseness, not multi-step debugging.** LoRA v2 cut total runtime from 674s to 606s and completion tokens from 7,619 to 6,834 because it learned crisp 1-shot `replace_in_file` calls, but it dropped `cart-mutable-default` and `paginate-boundary`, which require fixing 2–3 interacting bugs across turns.
3. **Next experiment (LoRA v3):** collect **multi-turn rejection-sampled debugging trajectories** (where a stronger teacher model edits, reads failing pytest output, and recovers across 2–3 turns) instead of single-hunk diffs, and evaluate on the 50-task `SWE-bench_Lite` slice.
