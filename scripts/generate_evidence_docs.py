"""
Generates Markdown Engineering Evidence Documents Directly from Executed `results/*.json` Reports:
1. `docs/FAILURE_EXPERIMENTS.md` (All 15 controlled failure experiments with verified before/after numbers)
"""

from __future__ import annotations

import json
from pathlib import Path


def render_failure_experiments_md(repo_root: Path) -> None:
    report_path = repo_root / "results" / "failure_experiments_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}")

    data = json.loads(report_path.read_text(encoding="utf-8"))
    lines = [
        "# Controlled Engineering Failure Experiments (`docs/FAILURE_EXPERIMENTS.md`)",
        "",
        f"- **Generated (UTC)**: `{data['generated_at_utc']}`",
        f"- **Experiments Executed**: `{data['total_experiments_executed']} / 15` (`all_verified_via_execution = {data['all_verified_via_execution']}`)",
        f"- **Total Suite Runtime**: `{data['elapsed_seconds']}s`",
        "- **Source Report**: [`results/failure_experiments_report.json`](../results/failure_experiments_report.json)",
        "",
        "Every incident below was injected, detected, diagnosed, remediated, and verified through actual code execution.",
        "",
        "---",
        "",
    ]

    for inc in data["incidents"]:
        lines.extend(
            [
                f"## {inc['incident_id']}: {inc['title']}",
                f"- **How Detected**: {inc['detection']}",
                f"- **Initial Hypothesis**: {inc['initial_hypothesis']}",
                f"- **Actual Root Cause**: {inc['actual_root_cause']}",
                "- **Investigation Steps**:",
                *[f"  - {s}" for s in inc["investigation_steps"]],
                f"- **Files & Components Involved**: {', '.join(f'`{c}`' for c in inc['components_involved'])}",
                f"- **Implemented Correction**: {inc['correction']}",
                f"- **Automated Regression Test**: `{inc['regression_test']}`",
                f"- **Measured Before Result**: `{json.dumps(inc['before_fix_result'])}`",
                f"- **Measured After Result**: `{json.dumps(inc['after_fix_result'])}`",
                f"- **Remaining Limitations**: {inc['remaining_limitations']}",
                "",
                "---",
                "",
            ]
        )

    out_path = repo_root / "docs" / "FAILURE_EXPERIMENTS.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[generate_evidence_docs] Wrote {out_path}")


if __name__ == "__main__":
    render_failure_experiments_md(Path(__file__).resolve().parents[1])
