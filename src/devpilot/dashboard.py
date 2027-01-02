"""Self-contained shadcn/ui-styled Eval & Ablation Dashboard for DevPilot (stdlib-only)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _attach_local_diffs(tasks: list[dict]) -> list[dict]:
    enriched = []
    for task in tasks:
        row = dict(task)
        run_dir = row.get("run_dir")
        if run_dir and not row.get("diff"):
            diff_file = Path(run_dir) / "patch.diff"
            if diff_file.is_file():
                try:
                    row["diff"] = diff_file.read_text()[:4_000]
                except OSError:
                    pass
        enriched.append(row)
    return enriched


def load_runs(
    results_dir: str | Path = "evals/results",
    history_path: str | Path | None = "evals/benchmark_history.json",
) -> tuple[list[dict], dict]:
    """Load committed benchmark history plus any local evals/results/*.json files (deduplicated)."""
    by_id: dict[str, dict] = {}
    training_curves: dict = {}

    if history_path is not None:
        hp = Path(history_path)
        if hp.is_file():
            raw = json.loads(hp.read_text())
            training_curves = raw.get("training_curves", {})
            for run in raw.get("runs", []):
                by_id[run["id"]] = run

    rdir = Path(results_dir)
    if rdir.is_dir():
        for path in sorted(rdir.glob("*.json")):
            if path.name.startswith("swebench_"):
                continue
            try:
                raw = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if "summary" not in raw or "tasks" not in raw:
                continue
            run_id = path.stem
            existing = by_id.get(run_id)
            label = existing["label"] if existing else f"Local run {run_id}"
            by_id[run_id] = {
                "id": run_id,
                "label": label,
                "summary": raw["summary"],
                "tasks": _attach_local_diffs(raw["tasks"]),
            }

    runs = [by_id[k] for k in sorted(by_id.keys())]
    return runs, training_curves


def render_dashboard_html(runs: list[dict], training_curves: dict) -> str:
    """Render a standalone shadcn/ui-styled HTML dashboard (dark + light theme, tabs, tooltips, diff viewer)."""
    ten_runs = [r for r in runs if r["summary"].get("total", 0) >= 10] or runs
    best_rate = max((r["summary"].get("resolve_rate", 0) for r in ten_runs), default=0)
    fastest = min((r["summary"].get("total_seconds", 0) for r in ten_runs), default=0)
    lowest_out = min((r["summary"].get("completion_tokens", 0) for r in ten_runs), default=0)
    best_eval_loss = min(
        (pt["loss"] for c in training_curves.values() for pt in c.get("eval", [])),
        default=0.0,
    )

    runs_json = json.dumps(runs).replace("</", "<\\/")
    curves_json = json.dumps(training_curves).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en" class="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DevPilot — Eval &amp; Ablation Dashboard</title>
<style>
  :root {{
    --background: #ffffff;
    --foreground: #09090b;
    --card: #ffffff;
    --card-elevated: #fafafa;
    --card-foreground: #09090b;
    --muted: #f4f4f5;
    --muted-foreground: #71717a;
    --border: #e4e4e7;
    --input: #e4e4e7;
    --ring: #18181b;
    --primary: #18181b;
    --primary-foreground: #fafafa;
    --chart-1: #0284c7;
    --chart-2: #7c3aed;
    --chart-3: #059669;
    --chart-4: #d97706;
    --success-bg: rgba(16, 185, 129, 0.12);
    --success-fg: #047857;
    --danger-bg: rgba(244, 63, 94, 0.12);
    --danger-fg: #be123c;
    --code-bg: #f8fafc;
    --diff-add-bg: rgba(16, 185, 129, 0.14);
    --diff-add-fg: #065f46;
    --diff-del-bg: rgba(244, 63, 94, 0.14);
    --diff-del-fg: #9f1239;
    --diff-hunk-fg: #0369a1;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.05);
    --shadow-md: 0 8px 24px rgba(0, 0, 0, 0.08);
    --radius: 0.625rem;
  }}

  html.dark {{
    --background: #09090b;
    --foreground: #fafafa;
    --card: #111114;
    --card-elevated: #18181b;
    --card-foreground: #fafafa;
    --muted: #18181b;
    --muted-foreground: #a1a1aa;
    --border: #27272a;
    --input: #27272a;
    --ring: #d4d4d8;
    --primary: #fafafa;
    --primary-foreground: #09090b;
    --chart-1: #38bdf8;
    --chart-2: #a78bfa;
    --chart-3: #34d399;
    --chart-4: #fbbf24;
    --success-bg: rgba(16, 185, 129, 0.16);
    --success-fg: #34d399;
    --danger-bg: rgba(244, 63, 94, 0.16);
    --danger-fg: #fb7185;
    --code-bg: #0b0b0e;
    --diff-add-bg: rgba(16, 185, 129, 0.16);
    --diff-add-fg: #6ee7b7;
    --diff-del-bg: rgba(244, 63, 94, 0.16);
    --diff-del-fg: #fda4af;
    --diff-hunk-fg: #38bdf8;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35);
    --shadow-md: 0 10px 30px rgba(0, 0, 0, 0.5);
  }}

  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--background);
    color: var(--foreground);
    -webkit-font-smoothing: antialiased;
    line-height: 1.5;
  }}
  code, pre, .mono {{
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .num {{ font-variant-numeric: tabular-nums; }}

  /* Sticky glassmorphic navbar */
  .topbar {{
    position: sticky;
    top: 0;
    z-index: 40;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    background: color-mix(in srgb, var(--background) 82%, transparent);
    border-bottom: 1px solid var(--border);
  }}
  .topbar-inner {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .brand-mark {{
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: var(--primary);
    color: var(--primary-foreground);
    display: grid;
    place-items: center;
    font-weight: 700;
    font-size: 14px;
  }}
  .brand-title {{ font-weight: 600; font-size: 15px; letter-spacing: -0.01em; }}
  .brand-sub {{ font-size: 12px; color: var(--muted-foreground); }}

  /* Accessible shadcn Tabs */
  .tablist {{
    display: inline-flex;
    background: var(--muted);
    padding: 3px;
    border-radius: 8px;
    border: 1px solid var(--border);
    gap: 2px;
  }}
  .tab {{
    appearance: none;
    border: 0;
    background: transparent;
    color: var(--muted-foreground);
    font-size: 13px;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: 6px;
    cursor: pointer;
    transition: background 140ms ease, color 140ms ease;
  }}
  .tab:hover {{ color: var(--foreground); }}
  .tab[aria-selected="true"] {{
    background: var(--card);
    color: var(--foreground);
    box-shadow: var(--shadow-sm);
  }}
  .tab:focus-visible, .btn:focus-visible, input:focus-visible, select:focus-visible {{
    outline: 2px solid var(--ring);
    outline-offset: 2px;
  }}

  .actions {{ display: flex; align-items: center; gap: 8px; }}
  .btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--card);
    color: var(--foreground);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    transition: background 140ms ease, border-color 140ms ease;
  }}
  .btn:hover {{ background: var(--muted); }}
  .btn-icon {{ padding: 6px 8px; }}
  .btn-sm {{ padding: 4px 8px; font-size: 11.5px; }}
  .btn.active {{
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
  }}

  /* Main layout */
  .container {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 24px;
  }}
  .panel[hidden] {{ display: none; }}

  /* KPI Grid */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
    box-shadow: var(--shadow-sm);
  }}
  .kpi-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 500;
    color: var(--muted-foreground);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 8px 0 4px;
  }}
  .kpi-note {{
    font-size: 12px;
    color: var(--muted-foreground);
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .delta {{
    display: inline-flex;
    align-items: center;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    background: var(--success-bg);
    color: var(--success-fg);
  }}

  .chart-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 16px;
    margin-bottom: 20px;
  }}
  .card-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  .card-title {{ margin: 0; font-size: 14.5px; font-weight: 600; }}
  .card-desc {{ margin: 2px 0 0; font-size: 12.5px; color: var(--muted-foreground); }}
  .chart-svg {{ width: 100%; height: auto; display: block; overflow: visible; }}
  .bar-rect {{ transition: opacity 140ms ease; cursor: pointer; }}
  .bar-rect:hover {{ opacity: 0.82; }}
  .dot-pt {{ cursor: pointer; transition: r 120ms ease; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted-foreground); margin-bottom: 8px; }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .legend-swatch {{ width: 8px; height: 8px; border-radius: 999px; display: inline-block; }}

  /* Floating popover tooltip */
  #tooltip {{
    position: fixed;
    pointer-events: none;
    z-index: 60;
    background: var(--card-elevated);
    color: var(--foreground);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
    box-shadow: var(--shadow-md);
    opacity: 0;
    transform: translate(-50%, -115%);
    transition: opacity 100ms ease;
    max-width: 280px;
  }}
  #tooltip.show {{ opacity: 1; }}
  #tooltip .tt-title {{ font-weight: 600; margin-bottom: 3px; }}
  #tooltip .tt-row {{ color: var(--muted-foreground); display: flex; justify-content: space-between; gap: 12px; }}

  /* Tables & Matrix */
  .table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  thead th {{ background: var(--muted); color: var(--muted-foreground); font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  tbody tr:hover {{ background: color-mix(in srgb, var(--muted) 55%, transparent); }}
  tfoot td {{ background: var(--muted); font-weight: 600; }}
  .sticky-col {{ position: sticky; left: 0; background: var(--card); z-index: 2; border-right: 1px solid var(--border); }}
  thead .sticky-col, tfoot .sticky-col {{ background: var(--muted); }}

  /* Badges & Pills */
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
  }}
  .pill.pass {{ background: var(--success-bg); color: var(--success-fg); }}
  .pill.fail {{ background: var(--danger-bg); color: var(--danger-fg); }}
  .pill.neutral {{ background: var(--muted); color: var(--muted-foreground); }}

  /* Controls & Inspector */
  .controls {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }}
  .input, .select {{
    background: var(--card);
    color: var(--foreground);
    border: 1px solid var(--input);
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 13px;
  }}
  .input {{ min-width: 220px; }}
  .task-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .task-card {{
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--card-elevated);
    overflow: hidden;
  }}
  .task-summary {{
    list-style: none;
    cursor: pointer;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .task-summary::-webkit-details-marker {{ display: none; }}
  .task-meta {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .task-body {{
    border-top: 1px solid var(--border);
    padding: 14px;
    background: var(--card);
    display: grid;
    gap: 12px;
  }}
  .section-lbl {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted-foreground);
    margin-bottom: 4px;
  }}
  .prose-box {{
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    font-size: 12.5px;
    white-space: pre-wrap;
    margin: 0;
  }}
  .diff-box {{
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow-x: auto;
    font-size: 12px;
    line-height: 1.5;
  }}
  .diff-line {{ display: block; padding: 0 10px; white-space: pre; }}
  .diff-add {{ background: var(--diff-add-bg); color: var(--diff-add-fg); }}
  .diff-del {{ background: var(--diff-del-bg); color: var(--diff-del-fg); }}
  .diff-hunk {{ color: var(--diff-hunk-fg); font-weight: 600; }}
  .diff-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 4px;
  }}
  @media (max-width: 640px) {{
    .container {{ padding: 14px; }}
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">DP</div>
      <div>
        <div class="brand-title">DevPilot Telemetry</div>
        <div class="brand-sub">Qwen2.5-Coder-7B · Apple Silicon MLX + Colab L4 QLoRA</div>
      </div>
    </div>

    <nav class="tablist" role="tablist" aria-label="Dashboard views">
      <button class="tab" role="tab" id="tab-overview" aria-controls="panel-overview" aria-selected="true">Overview</button>
      <button class="tab" role="tab" id="tab-matrix" aria-controls="panel-matrix" aria-selected="false">Ablation Matrix</button>
      <button class="tab" role="tab" id="tab-training" aria-controls="panel-training" aria-selected="false">Training Curves</button>
      <button class="tab" role="tab" id="tab-inspector" aria-controls="panel-inspector" aria-selected="false">Run Inspector</button>
    </nav>

    <div class="actions">
      <button class="btn" id="exportJsonBtn" title="Download all benchmark runs as JSON">Export JSON</button>
      <button class="btn btn-icon" id="themeToggle" aria-label="Toggle dark or light theme" title="Toggle theme">
        <span id="themeIcon" aria-hidden="true">☀</span>
      </button>
    </div>
  </div>
</header>

<main class="container">
  <!-- Overview Panel -->
  <section id="panel-overview" class="panel" role="tabpanel" aria-labelledby="tab-overview">
    <div class="kpi-grid">
      <div class="card">
        <div class="kpi-head"><span>Best 10-Task Resolve</span></div>
        <div class="kpi-val num">{best_rate:.0%}</div>
        <div class="kpi-note"><span class="delta">+10% vs PR #5</span><span>PR #6 Base &amp; LoRA v1</span></div>
      </div>
      <div class="card">
        <div class="kpi-head"><span>Fastest 10-Task Run</span></div>
        <div class="kpi-val num">{fastest:.1f}s</div>
        <div class="kpi-note"><span class="delta">-10% vs base</span><span>LoRA v2 (+Coder SFT)</span></div>
      </div>
      <div class="card">
        <div class="kpi-head"><span>Lowest Output Tokens</span></div>
        <div class="kpi-val num">{lowest_out:,}</div>
        <div class="kpi-note"><span class="delta">-10% tokens</span><span>10-task completion budget</span></div>
      </div>
      <div class="card">
        <div class="kpi-head"><span>Best Colab Eval Loss</span></div>
        <div class="kpi-val num">{best_eval_loss:.3f}</div>
        <div class="kpi-note"><span class="delta">{len(runs)} runs</span><span>{len(training_curves)} QLoRA training curves</span></div>
      </div>
    </div>

    <div class="chart-grid">
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">Resolve Rate Across Milestones (%)</h3>
            <p class="card-desc">Starter 2-task progression (PR #1–#4) and 10-task suite (PR #5–LoRA v3)</p>
          </div>
        </div>
        <div id="chartResolve"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">Colab L4 Validation Loss</h3>
            <p class="card-desc">300-step QLoRA runs (r=16, bf16) across v1, v2, and v3 datasets</p>
          </div>
        </div>
        <div id="chartLossOverview"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">10-Task Total Latency (seconds)</h3>
            <p class="card-desc">Lower is faster · measured end-to-end on Apple M4 + Docker + MCP</p>
          </div>
        </div>
        <div id="chartLatency"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">10-Task Completion Tokens</h3>
            <p class="card-desc">Output token volume directly governs local inference latency and API cost</p>
          </div>
        </div>
        <div id="chartTokens"></div>
      </div>
    </div>
  </section>

  <!-- Matrix Panel -->
  <section id="panel-matrix" class="panel" role="tabpanel" aria-labelledby="tab-matrix" hidden>
    <div class="card">
      <div class="card-head">
        <div>
          <h3 class="card-title">10-Task Ablation Matrix</h3>
          <p class="card-desc">Side-by-side pass/fail and runtime across every 10-task benchmark run</p>
        </div>
        <input id="matrixFilter" class="input" type="search" placeholder="Filter by task or category..." aria-label="Filter matrix tasks">
      </div>
      <div id="matrixTable"></div>
    </div>
  </section>

  <!-- Training Curves Panel -->
  <section id="panel-training" class="panel" role="tabpanel" aria-labelledby="tab-training" hidden>
    <div class="card" style="margin-bottom:16px;">
      <div class="card-head">
        <div>
          <h3 class="card-title">Colab L4 QLoRA Training &amp; Validation Loss</h3>
          <p class="card-desc">Qwen2.5-Coder-7B-Instruct-bnb-4bit · 40.37M trainable parameters (0.53%)</p>
        </div>
        <div class="actions">
          <button class="btn active" id="modeEvalBtn">Validation Loss</button>
          <button class="btn" id="modeTrainBtn">Training Loss</button>
        </div>
      </div>
      <div id="chartLossFull"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div>
          <h3 class="card-title">Checkpoint Loss Table</h3>
          <p class="card-desc">Recorded from Hugging Face TRL trainer_state.json every 50 steps</p>
        </div>
      </div>
      <div id="lossTable"></div>
    </div>
  </section>

  <!-- Inspector Panel -->
  <section id="panel-inspector" class="panel" role="tabpanel" aria-labelledby="tab-inspector" hidden>
    <div class="card">
      <div class="card-head">
        <div>
          <h3 class="card-title">Run Inspector</h3>
          <p class="card-desc" id="inspectorMeta">Inspect per-task plans, critic verdicts, and syntax-highlighted diffs</p>
        </div>
      </div>
      <div class="controls">
        <select id="runSelect" class="select" aria-label="Select evaluation run"></select>
        <input id="taskSearch" class="input" type="search" placeholder="Search task id or category..." aria-label="Search tasks">
        <div class="actions" role="group" aria-label="Filter by status">
          <button class="btn btn-sm active" data-status="all">All</button>
          <button class="btn btn-sm" data-status="resolved">Resolved</button>
          <button class="btn btn-sm" data-status="failed">Failed</button>
        </div>
      </div>
      <div id="taskList" class="task-list"></div>
    </div>
  </section>
</main>

<div id="tooltip" role="tooltip"></div>

<script>
const RUNS = {runs_json};
const CURVES = {curves_json};
const TEN_RUNS = RUNS.filter(r => (r.summary.total || 0) >= 10);
const PALETTE = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)"];

// Theme toggle with localStorage
(function initTheme() {{
  const saved = localStorage.getItem("devpilot-theme");
  const isDark = saved ? saved === "dark" : true;
  document.documentElement.classList.toggle("dark", isDark);
  document.getElementById("themeIcon").textContent = isDark ? "☀" : "☾";
}})();

document.getElementById("themeToggle").addEventListener("click", () => {{
  const isDark = document.documentElement.classList.toggle("dark");
  localStorage.setItem("devpilot-theme", isDark ? "dark" : "light");
  document.getElementById("themeIcon").textContent = isDark ? "☀" : "☾";
}});

// Accessible tab switching + arrow-key navigation
const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
function selectTab(tab) {{
  tabs.forEach(t => {{
    const active = t === tab;
    t.setAttribute("aria-selected", active ? "true" : "false");
    document.getElementById(t.getAttribute("aria-controls")).hidden = !active;
  }});
}}
tabs.forEach((tab, idx) => {{
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (e) => {{
    if (e.key === "ArrowRight") {{ tabs[(idx + 1) % tabs.length].focus(); selectTab(tabs[(idx + 1) % tabs.length]); }}
    if (e.key === "ArrowLeft") {{ tabs[(idx - 1 + tabs.length) % tabs.length].focus(); selectTab(tabs[(idx - 1 + tabs.length) % tabs.length]); }}
  }});
}});

// Export JSON
document.getElementById("exportJsonBtn").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify({{ runs: RUNS, training_curves: CURVES }}, null, 2)], {{ type: "application/json" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "devpilot-benchmarks.json";
  a.click();
  URL.revokeObjectURL(url);
}});

// Floating tooltip helpers
const tooltip = document.getElementById("tooltip");
function showTip(evt, title, rows) {{
  tooltip.innerHTML = `<div class="tt-title">${{esc(title)}}</div>` + rows.map(([k, v]) => `<div class="tt-row"><span>${{esc(k)}}</span><strong class="num">${{esc(v)}}</strong></div>`).join("");
  tooltip.style.left = evt.clientX + "px";
  tooltip.style.top = evt.clientY + "px";
  tooltip.classList.add("show");
}}
function moveTip(evt) {{
  tooltip.style.left = evt.clientX + "px";
  tooltip.style.top = evt.clientY + "px";
}}
function hideTip() {{ tooltip.classList.remove("show"); }}

function esc(s) {{
  return String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
}}

function renderBarChart(containerId, runs, metric, unit, colorVar) {{
  const el = document.getElementById(containerId);
  if (!runs.length) {{ el.innerHTML = '<p class="card-desc">No runs available.</p>'; return; }}
  const W = 560, H = 220, padL = 46, padR = 14, padT = 22, padB = 54;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const vals = runs.map(r => metric === "resolve_rate" ? Math.round((r.summary.resolve_rate || 0) * 100) : Number(r.summary[metric] || 0));
  const maxVal = metric === "resolve_rate" ? 100 : Math.max(...vals, 1) * 1.1;
  const slot = plotW / runs.length;
  const barW = Math.min(40, slot * 0.58);

  let grid = "";
  for (let i = 0; i <= 4; i++) {{
    const frac = i / 4;
    const y = padT + plotH - frac * plotH;
    const tick = Math.round(maxVal * frac);
    grid += `<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="var(--border)" stroke-dasharray="${{i === 0 ? '' : '3 3'}}"/>`;
    grid += `<text x="${{padL - 8}}" y="${{(y + 3).toFixed(1)}}" text-anchor="end" fill="var(--muted-foreground)" font-size="10" class="num">${{tick}}</text>`;
  }}

  let bars = "";
  runs.forEach((r, i) => {{
    const val = vals[i];
    const bh = Math.max((val / maxVal) * plotH, 2);
    const x = padL + i * slot + (slot - barW) / 2;
    const y = padT + plotH - bh;
    const shortLbl = r.label.split(":")[0].slice(0, 11);
    const valTxt = `${{val.toLocaleString()}}${{unit}}`;
    bars += `<rect class="bar-rect" data-idx="${{i}}" x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{barW.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="5" fill="${{colorVar}}"/>`;
    bars += `<text x="${{(x + barW / 2).toFixed(1)}}" y="${{(y - 6).toFixed(1)}}" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600" class="num">${{esc(valTxt)}}</text>`;
    bars += `<text x="${{(x + barW / 2).toFixed(1)}}" y="${{H - 22}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">${{esc(shortLbl)}}</text>`;
  }});

  el.innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" class="chart-svg">${{grid}}${{bars}}</svg>`;
  el.querySelectorAll(".bar-rect").forEach(rect => {{
    const r = runs[Number(rect.dataset.idx)];
    rect.addEventListener("mouseenter", e => showTip(e, r.label, [
      ["Resolved", `${{r.summary.resolved}}/${{r.summary.total}} (${{Math.round(r.summary.resolve_rate*100)}}%)`],
      ["Latency", `${{r.summary.total_seconds}}s`],
      ["Tokens in/out", `${{r.summary.prompt_tokens.toLocaleString()}} / ${{r.summary.completion_tokens.toLocaleString()}}`],
    ]));
    rect.addEventListener("mousemove", moveTip);
    rect.addEventListener("mouseleave", hideTip);
  }});
}}

function renderLossChart(containerId, mode, height = 220) {{
  const el = document.getElementById(containerId);
  const names = Object.keys(CURVES);
  if (!names.length) {{ el.innerHTML = '<p class="card-desc">No training curves recorded.</p>'; return; }}
  const allPts = names.flatMap(n => (CURVES[n][mode] || []));
  if (!allPts.length) return;
  const W = 560, H = height, padL = 46, padR = 18, padT = 18, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxStep = Math.max(...allPts.map(p => p.step), 1);
  const minL = Math.min(...allPts.map(p => p.loss)) * 0.92;
  const maxL = Math.max(...allPts.map(p => p.loss)) * 1.06;
  const span = Math.max(maxL - minL, 0.01);

  let grid = "";
  for (let i = 0; i <= 4; i++) {{
    const frac = i / 4;
    const y = padT + plotH - frac * plotH;
    const lv = minL + span * frac;
    grid += `<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="var(--border)" stroke-dasharray="${{i === 0 ? '' : '3 3'}}"/>`;
    grid += `<text x="${{padL - 8}}" y="${{(y + 3).toFixed(1)}}" text-anchor="end" fill="var(--muted-foreground)" font-size="10" class="num">${{lv.toFixed(2)}}</text>`;
  }}
  [0, 50, 100, 150, 200, 250, 300].filter(s => s <= maxStep).forEach(s => {{
    const x = padL + (s / maxStep) * plotW;
    grid += `<text x="${{x.toFixed(1)}}" y="${{H - 10}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="10" class="num">${{s}}</text>`;
  }});

  let legend = '<div class="legend">';
  let paths = "";
  let dots = "";
  names.forEach((name, idx) => {{
    const color = PALETTE[idx % PALETTE.length];
    const pts = CURVES[name][mode] || [];
    legend += `<span class="legend-item"><span class="legend-swatch" style="background:${{color}}"></span>${{esc(name)}}</span>`;
    const coords = pts.map(p => [padL + (p.step / maxStep) * plotW, padT + plotH - ((p.loss - minL) / span) * plotH, p.step, p.loss]);
    if (coords.length) {{
      const d = coords.map((c, j) => `${{j === 0 ? 'M' : 'L'}}${{c[0].toFixed(1)}},${{c[1].toFixed(1)}}`).join(" ");
      paths += `<path d="${{d}}" fill="none" stroke="${{color}}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>`;
      coords.forEach(([x, y, step, loss]) => {{
        dots += `<circle class="dot-pt" data-name="${{esc(name)}}" data-step="${{step}}" data-loss="${{loss.toFixed(3)}}" cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="4" fill="${{color}}" stroke="var(--card)" stroke-width="1.5"/>`;
      }});
    }}
  }});
  legend += "</div>";
  el.innerHTML = legend + `<svg viewBox="0 0 ${{W}} ${{H}}" class="chart-svg">${{grid}}${{paths}}${{dots}}</svg>`;
  el.querySelectorAll(".dot-pt").forEach(dot => {{
    dot.addEventListener("mouseenter", e => showTip(e, dot.dataset.name, [
      ["Step", dot.dataset.step],
      [mode === "eval" ? "Eval Loss" : "Train Loss", dot.dataset.loss],
    ]));
    dot.addEventListener("mousemove", moveTip);
    dot.addEventListener("mouseleave", hideTip);
  }});
}}

function renderMatrix(query = "") {{
  const el = document.getElementById("matrixTable");
  if (!TEN_RUNS.length) {{ el.innerHTML = '<p class="card-desc">No 10-task runs found.</p>'; return; }}
  const q = query.trim().toLowerCase();
  const tasks = TEN_RUNS[TEN_RUNS.length - 1].tasks.filter(t => !q || t.id.toLowerCase().includes(q) || (t.category || "").toLowerCase().includes(q));
  const head = TEN_RUNS.map(r => `<th>${{esc(r.label.split(":")[0])}}</th>`).join("");
  const body = tasks.map(ref => {{
    const cells = TEN_RUNS.map(r => {{
      const m = r.tasks.find(t => t.id === ref.id);
      if (!m) return "<td>—</td>";
      const ok = m.status === "resolved";
      return `<td class="num"><span class="pill ${{ok ? 'pass' : 'fail'}}">${{ok ? 'PASS' : 'FAIL'}} · ${{Math.round(m.seconds)}}s</span></td>`;
    }}).join("");
    return `<tr><td class="sticky-col"><code>${{esc(ref.id)}}</code></td><td><span class="pill neutral">${{esc(ref.category || '-')}}</span></td>${{cells}}</tr>`;
  }}).join("");
  const foot = TEN_RUNS.map(r => `<td class="num">${{r.summary.resolved}}/${{r.summary.total}} (${{Math.round(r.summary.resolve_rate*100)}}%)</td>`).join("");
  el.innerHTML = `<div class="table-wrap"><table><thead><tr><th class="sticky-col">Task</th><th>Category</th>${{head}}</tr></thead><tbody>${{body}}</tbody><tfoot><tr><td class="sticky-col">Total</td><td></td>${{foot}}</tr></tfoot></table></div>`;
}}

function renderLossTable() {{
  const el = document.getElementById("lossTable");
  const names = Object.keys(CURVES);
  const steps = [10, 50, 100, 150, 200, 250, 300];
  const head = names.map(n => `<th>${{esc(n.split("(")[0].trim())}} Train</th><th>${{esc(n.split("(")[0].trim())}} Eval</th>`).join("");
  const rows = steps.map(step => {{
    const cells = names.map(n => {{
      const tr = (CURVES[n].train || []).find(p => p.step === step);
      const ev = (CURVES[n].eval || []).find(p => p.step === step);
      return `<td class="num">${{tr ? tr.loss.toFixed(3) : '—'}}</td><td class="num">${{ev ? ev.loss.toFixed(3) : '—'}}</td>`;
    }}).join("");
    return `<tr><td class="num"><strong>${{step}}</strong></td>${{cells}}</tr>`;
  }}).join("");
  el.innerHTML = `<div class="table-wrap"><table><thead><tr><th>Step</th>${{head}}</tr></thead><tbody>${{rows}}</tbody></table></div>`;
}}

function renderDiffHtml(diffText) {{
  return diffText.split("\\n").map(line => {{
    let cls = "diff-line";
    if (line.startsWith("+") && !line.startsWith("+++")) cls += " diff-add";
    else if (line.startsWith("-") && !line.startsWith("---")) cls += " diff-del";
    else if (line.startsWith("@@")) cls += " diff-hunk";
    return `<span class="${{cls}}">${{esc(line)}}</span>`;
  }}).join("");
}}

// Inspector state
let inspectorStatus = "all";
const runSelect = document.getElementById("runSelect");
RUNS.forEach((r, i) => {{
  const opt = document.createElement("option");
  opt.value = i;
  opt.textContent = `${{r.label}} — ${{r.summary.resolved}}/${{r.summary.total}} (${{Math.round(r.summary.resolve_rate*100)}}%)`;
  runSelect.appendChild(opt);
}});
runSelect.value = String(Math.max(RUNS.length - 1, 0));

function renderInspector() {{
  const r = RUNS[Number(runSelect.value)];
  if (!r) return;
  const q = document.getElementById("taskSearch").value.trim().toLowerCase();
  document.getElementById("inspectorMeta").textContent =
    `${{r.label}} · ${{r.summary.resolved}}/${{r.summary.total}} resolved · ${{r.summary.total_seconds}}s · ${{r.summary.prompt_tokens.toLocaleString()}} in / ${{r.summary.completion_tokens.toLocaleString()}} out tokens`;

  const tasks = r.tasks.filter(t => {{
    if (inspectorStatus !== "all" && t.status !== inspectorStatus) return false;
    if (q && !t.id.toLowerCase().includes(q) && !(t.category || "").toLowerCase().includes(q)) return false;
    return true;
  }});

  const list = document.getElementById("taskList");
  if (!tasks.length) {{
    list.innerHTML = '<p class="card-desc">No tasks match the current filter.</p>';
    return;
  }}
  list.innerHTML = tasks.map((t, idx) => {{
    const ok = t.status === "resolved";
    const critic = t.critic_approved === true ? '<span class="pill pass">Critic: Approved</span>'
      : (t.critic_approved === false ? '<span class="pill fail">Critic: Rejected</span>' : '');
    const diffSection = t.diff ? `
      <div>
        <div class="diff-head">
          <div class="section-lbl">Patch (git diff)</div>
          <button class="btn btn-sm copy-diff" data-idx="${{idx}}">Copy diff</button>
        </div>
        <div class="diff-box mono">${{renderDiffHtml(t.diff)}}</div>
      </div>` : "";
    return `
      <details class="task-card">
        <summary class="task-summary">
          <div class="task-meta">
            <span class="pill ${{ok ? 'pass' : 'fail'}}">${{esc(t.status.toUpperCase())}}</span>
            <code>${{esc(t.id)}}</code>
            <span class="pill neutral">${{esc(t.category || 'starter')}}</span>
            ${{critic}}
          </div>
          <div class="task-meta num" style="font-size:12px;color:var(--muted-foreground);">
            <span>Attempts: ${{t.attempts ?? '-'}}</span>
            <span>·</span>
            <span>${{t.seconds}}s</span>
          </div>
        </summary>
        <div class="task-body">
          ${{t.plan ? `<div><div class="section-lbl">Planner</div><pre class="prose-box">${{esc(t.plan)}}</pre></div>` : ""}}
          ${{t.summary ? `<div><div class="section-lbl">Coder Summary</div><pre class="prose-box">${{esc(t.summary)}}</pre></div>` : ""}}
          ${{diffSection}}
        </div>
      </details>`;
  }}).join("");

  list.querySelectorAll(".copy-diff").forEach(btn => {{
    const diffTxt = tasks[Number(btn.dataset.idx)].diff || "";
    btn.addEventListener("click", () => {{
      navigator.clipboard?.writeText(diffTxt);
      btn.textContent = "Copied!";
      setTimeout(() => {{ btn.textContent = "Copy diff"; }}, 1200);
    }});
  }});
}}

runSelect.addEventListener("change", renderInspector);
document.getElementById("taskSearch").addEventListener("input", renderInspector);
document.getElementById("matrixFilter").addEventListener("input", e => renderMatrix(e.target.value));
document.querySelectorAll("[data-status]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    inspectorStatus = btn.dataset.status;
    document.querySelectorAll("[data-status]").forEach(b => b.classList.toggle("active", b === btn));
    renderInspector();
  }});
}});

// Training chart mode toggle
document.getElementById("modeEvalBtn").addEventListener("click", () => {{
  document.getElementById("modeEvalBtn").classList.add("active");
  document.getElementById("modeTrainBtn").classList.remove("active");
  renderLossChart("chartLossFull", "eval", 270);
}});
document.getElementById("modeTrainBtn").addEventListener("click", () => {{
  document.getElementById("modeTrainBtn").classList.add("active");
  document.getElementById("modeEvalBtn").classList.remove("active");
  renderLossChart("chartLossFull", "train", 270);
}});

// Initial render
renderBarChart("chartResolve", RUNS, "resolve_rate", "%", "var(--chart-1)");
renderLossChart("chartLossOverview", "eval", 220);
renderBarChart("chartLatency", TEN_RUNS, "total_seconds", "s", "var(--chart-2)");
renderBarChart("chartTokens", TEN_RUNS, "completion_tokens", "", "var(--chart-3)");
renderMatrix();
renderLossChart("chartLossFull", "eval", 270);
renderLossTable();
renderInspector();
</script>
</body>
</html>
"""


def serve_dashboard(
    results_dir: str | Path = "evals/results",
    history_path: str | Path | None = "evals/benchmark_history.json",
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Serve the live DevPilot dashboard over local HTTP."""
    rdir = Path(results_dir)
    hpath = Path(history_path) if history_path is not None else None

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            runs, curves = load_runs(rdir, hpath)
            if self.path == "/api/runs":
                body = json.dumps({"runs": runs, "training_curves": curves}).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                body = render_dashboard_html(runs, curves).encode("utf-8")
                content_type = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"DevPilot dashboard running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
