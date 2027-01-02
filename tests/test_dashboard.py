"""Unit tests for the shadcn/ui-styled Eval & Ablation Dashboard."""

import json
from pathlib import Path

from devpilot import cli
from devpilot.dashboard import load_runs, render_dashboard_html

ROOT = Path(__file__).resolve().parents[1]


def test_load_runs_reads_history_and_merges_local_results(tmp_path):
    local_result = {
        "summary": {
            "resolved": 2,
            "total": 2,
            "resolve_rate": 1.0,
            "total_seconds": 12.5,
            "prompt_tokens": 1000,
            "completion_tokens": 120,
        },
        "tasks": [
            {"id": "stats-mean-off-by-one", "category": "off-by-one", "status": "resolved", "seconds": 6.0},
            {"id": "slugify-uppercase", "category": "string-handling", "status": "resolved", "seconds": 6.5},
        ],
    }
    (tmp_path / "20270103-010101.json").write_text(json.dumps(local_result))

    runs, curves = load_runs(tmp_path, ROOT / "evals" / "benchmark_history.json")
    ids = [r["id"] for r in runs]
    assert "20261231-224758" in ids
    assert "20270102-122433" in ids  # LoRA v3
    assert "20270103-010101" in ids
    assert len(curves) == 3


def test_render_dashboard_html_and_cli_export(tmp_path):
    runs, curves = load_runs(tmp_path, ROOT / "evals" / "benchmark_history.json")
    page = render_dashboard_html(runs, curves)
    assert "DevPilot Telemetry" in page
    assert 'role="tablist"' in page
    assert 'id="themeToggle"' in page
    assert 'id="exportJsonBtn"' in page
    assert "diff-add" in page
    assert "LoRA v3" in page

    export_path = tmp_path / "report.html"
    rc = cli.main([
        "dashboard",
        "--export", str(export_path),
        "--results-dir", str(tmp_path),
        "--history", str(ROOT / "evals" / "benchmark_history.json"),
    ])
    assert rc == 0
    assert export_path.is_file() and export_path.stat().st_size > 10_000
