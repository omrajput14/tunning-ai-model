"""Self-contained Eval & Ablation Dashboard for DevPilot (stdlib-only, no external CDN)."""

from __future__ import annotations

import html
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


def _svg_bar_chart(runs: list[dict], metric: str, title: str, unit: str, color: str) -> str:
    if not runs:
        return ""
    width, height = 560, 210
    pad_l, pad_r, pad_t, pad_b = 48, 16, 26, 52
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    values = []
    for r in runs:
        s = r["summary"]
        if metric == "resolve_rate":
            values.append(round(s.get("resolve_rate", 0) * 100, 1))
        elif metric == "total_seconds":
            values.append(float(s.get("total_seconds", 0)))
        else:
            values.append(float(s.get("completion_tokens", 0)))

    max_val = 100.0 if metric == "resolve_rate" else max(max(values, default=1.0), 1.0)
    bar_slot = plot_w / max(len(runs), 1)
    bar_w = min(42.0, bar_slot * 0.62)

    bars = []
    for idx, (r, val) in enumerate(zip(runs, values)):
        bh = (val / max_val) * plot_h
        x = pad_l + idx * bar_slot + (bar_slot - bar_w) / 2
        y = pad_t + plot_h - bh
        short_label = r["label"].split(":")[0][:14]
        val_txt = f"{val:.0f}{unit}"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(bh, 2):.1f}" '
            f'rx="4" fill="{color}"><title>{html.escape(r["label"])}: {val_txt}</title></rect>'
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
            f'fill="#e2e8f0" font-size="10">{html.escape(val_txt)}</text>'
            f'<text x="{x + bar_w / 2:.1f}" y="{height - 20}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="9">{html.escape(short_label)}</text>'
        )

    return (
        f'<div class="card"><h3>{html.escape(title)}</h3>'
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        + "".join(bars)
        + "</svg></div>"
    )


def _svg_loss_chart(training_curves: dict) -> str:
    if not training_curves:
        return ""
    width, height = 560, 210
    pad_l, pad_r, pad_t, pad_b = 46, 18, 28, 36
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_eval = [pt for curve in training_curves.values() for pt in curve.get("eval", [])]
    if not all_eval:
        return ""
    max_step = max(pt["step"] for pt in all_eval)
    min_loss = min(pt["loss"] for pt in all_eval) * 0.9
    max_loss = max(pt["loss"] for pt in all_eval) * 1.05
    span = max(max_loss - min_loss, 0.01)

    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24"]
    series_svg = []
    legend_items = []
    for i, (name, curve) in enumerate(training_curves.items()):
        color = palette[i % len(palette)]
        pts = curve.get("eval", [])
        coords = []
        for pt in pts:
            x = pad_l + (pt["step"] / max(max_step, 1)) * plot_w
            y = pad_t + plot_h - ((pt["loss"] - min_loss) / span) * plot_h
            coords.append((x, y, pt["step"], pt["loss"]))
        if coords:
            d = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y, _, _) in enumerate(coords))
            series_svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for x, y, step, loss in coords:
                series_svg.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}">'
                    f"<title>{html.escape(name)} step {step}: eval_loss={loss:.3f}</title></circle>"
                )
            legend_items.append(f'<span style="color:{color}">● {html.escape(name)}</span>')

    return (
        '<div class="card"><h3>Colab L4 Validation Loss</h3>'
        f'<div class="legend">{" ".join(legend_items)}</div>'
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#334155"/>'
        f'<text x="8" y="{pad_t + 6}" fill="#94a3b8" font-size="10">{max_loss:.2f}</text>'
        f'<text x="8" y="{pad_t + plot_h}" fill="#94a3b8" font-size="10">{min_loss:.2f}</text>'
        f'<text x="{pad_l}" y="{height - 10}" fill="#94a3b8" font-size="10">step 0</text>'
        f'<text x="{width - pad_r}" y="{height - 10}" text-anchor="end" fill="#94a3b8" font-size="10">step {max_step}</text>'
        + "".join(series_svg)
        + "</svg></div>"
    )


def _ten_task_matrix(runs: list[dict]) -> str:
    ten_runs = [r for r in runs if r["summary"].get("total", 0) >= 10]
    if not ten_runs:
        return ""
    task_ids = [t["id"] for t in ten_runs[-1]["tasks"]]
    headers = "".join(f"<th>{html.escape(r['label'].split(':')[0])}</th>" for r in ten_runs)

    rows_html = []
    for tid in task_ids:
        cells = []
        cat = ""
        for r in ten_runs:
            match = next((t for t in r["tasks"] if t["id"] == tid), None)
            if match:
                cat = match.get("category", cat)
                ok = match["status"] == "resolved"
                badge = "pass" if ok else "fail"
                txt = f"PASS ({match['seconds']:.0f}s)" if ok else f"FAIL ({match['seconds']:.0f}s)"
                cells.append(f'<td><span class="pill {badge}">{txt}</span></td>')
            else:
                cells.append("<td>-</td>")
        rows_html.append(
            f"<tr><td><code>{html.escape(tid)}</code></td>"
            f'<td class="muted">{html.escape(cat)}</td>'
            + "".join(cells)
            + "</tr>"
        )

    return (
        '<div class="card"><h3>10-Task Ablation Matrix</h3>'
        '<div class="table-wrap"><table><thead><tr><th>Task</th><th>Category</th>'
        + headers
        + "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div></div>"
    )


def render_dashboard_html(runs: list[dict], training_curves: dict) -> str:
    """Render a standalone HTML dashboard showing all runs, charts, matrix, and per-task details."""
    ten_runs = [r for r in runs if r["summary"].get("total", 0) >= 10] or runs
    best_rate = max((r["summary"].get("resolve_rate", 0) for r in ten_runs), default=0)
    fastest = min((r["summary"].get("total_seconds", 0) for r in ten_runs), default=0)
    lowest_out = min((r["summary"].get("completion_tokens", 0) for r in ten_runs), default=0)
    best_eval_loss = min(
        (pt["loss"] for c in training_curves.values() for pt in c.get("eval", [])),
        default=0.0,
    )

    payload_json = json.dumps(runs).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DevPilot Eval &amp; Ablation Dashboard</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --pass:#16a34a; --fail:#dc2626; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  h1 {{ margin:0 0 4px; font-size:24px; }}
  .sub {{ color:var(--muted); margin:0 0 20px; font-size:14px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .kpi .lbl {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .kpi .val {{ font-size:26px; font-weight:700; margin-top:6px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; }}
  .card h3 {{ margin:0 0 10px; font-size:15px; }}
  .chart {{ width:100%; height:auto; display:block; }}
  .legend {{ font-size:12px; display:flex; gap:14px; flex-wrap:wrap; margin-bottom:6px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  .muted {{ color:var(--muted); }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
  .pill.pass {{ background:rgba(22,163,74,.2); color:#4ade80; }}
  .pill.fail {{ background:rgba(220,38,38,.2); color:#f87171; }}
  select {{ background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }}
  details {{ margin-top:6px; }}
  summary {{ cursor:pointer; color:#38bdf8; font-size:12px; }}
  pre {{ background:#0b1120; padding:10px; border-radius:6px; overflow-x:auto; font-size:12px; color:#cbd5e1; white-space:pre-wrap; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>DevPilot Eval &amp; Ablation Dashboard</h1>
  <p class="sub">{len(runs)} recorded evaluation runs · Qwen2.5-Coder-7B on Apple Silicon MLX + Colab L4 QLoRA</p>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Best 10-Task Resolve Rate</div><div class="val">{best_rate:.0%}</div></div>
    <div class="kpi"><div class="lbl">Fastest 10-Task Run</div><div class="val">{fastest:.1f}s</div></div>
    <div class="kpi"><div class="lbl">Lowest Completion Tokens</div><div class="val">{lowest_out:,}</div></div>
    <div class="kpi"><div class="lbl">Best Colab Eval Loss</div><div class="val">{best_eval_loss:.3f}</div></div>
  </div>
  <div class="grid">
    {_svg_bar_chart(runs, "resolve_rate", "Resolve Rate Across Milestones (%)", "%", "#38bdf8")}
    {_svg_loss_chart(training_curves)}
    {_svg_bar_chart(ten_runs, "total_seconds", "10-Task Total Latency (s)", "s", "#a78bfa")}
    {_svg_bar_chart(ten_runs, "completion_tokens", "10-Task Completion Tokens", "", "#34d399")}
  </div>
  {_ten_task_matrix(runs)}
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px;">
      <h3 style="margin:0;">Run Inspector</h3>
      <select id="runSelect"></select>
    </div>
    <div id="runDetail"></div>
  </div>
</div>
<script>
const RUNS = {payload_json};
const sel = document.getElementById("runSelect");
const detail = document.getElementById("runDetail");
RUNS.forEach((r, i) => {{
  const opt = document.createElement("option");
  opt.value = i;
  opt.textContent = `${{r.label}} — ${{r.summary.resolved}}/${{r.summary.total}} (${{Math.round(r.summary.resolve_rate*100)}}%)`;
  sel.appendChild(opt);
}});
function esc(s) {{ return String(s || "").replace(/[&<>]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;"}}[c])); }}
function renderRun(idx) {{
  const r = RUNS[idx];
  if (!r) return;
  const rows = r.tasks.map(t => {{
    const ok = t.status === "resolved";
    const diffBlock = t.diff ? `<details><summary>View patch.diff</summary><pre>${{esc(t.diff)}}</pre></details>` : "";
    const planBlock = t.plan ? `<details><summary>Plan &amp; summary</summary><pre>${{esc(t.plan)}}\\n\\n---\\n${{esc(t.summary)}}</pre></details>` : "";
    return `<tr>
      <td><code>${{esc(t.id)}}</code>${{planBlock}}${{diffBlock}}</td>
      <td class="muted">${{esc(t.category || "-")}}</td>
      <td><span class="pill ${{ok ? "pass" : "fail"}}">${{esc(t.status)}}</span></td>
      <td>${{t.attempts ?? "-"}}</td>
      <td>${{t.critic_approved === true ? "approved" : (t.critic_approved === false ? "rejected" : "-")}}</td>
      <td>${{t.seconds}}s</td>
    </tr>`;
  }}).join("");
  detail.innerHTML = `<p class="sub">Total: ${{r.summary.resolved}}/${{r.summary.total}} · ${{r.summary.total_seconds}}s · Tokens in/out: ${{r.summary.prompt_tokens}}/${{r.summary.completion_tokens}}</p>
    <div class="table-wrap"><table><thead><tr><th>Task</th><th>Category</th><th>Status</th><th>Attempts</th><th>Critic</th><th>Time</th></tr></thead><tbody>${{rows}}</tbody></table></div>`;
}}
sel.addEventListener("change", () => renderRun(Number(sel.value)));
if (RUNS.length) {{ sel.value = RUNS.length - 1; renderRun(RUNS.length - 1); }}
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
