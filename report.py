"""Print the run's validation table and optionally embed it in a README copy."""
import argparse
import json
import os
from pathlib import Path

from app import ROOT, read_rows, select_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", action="store_true")
    args = parser.parse_args()
    folder = Path(os.environ.get("REES46_RUN_DIR", ROOT / "model_artifacts"))
    rows = read_rows(folder / "validation_results.csv")
    name = select_model(rows)
    settings = json.loads((folder / "model_settings.json").read_text())
    lines = ["| Model | Validation Recall@20 | Status |", "| --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['Model']} | {row['Validation Recall@20'] or 'Unmeasured'} | {row['Status']} |")
    lines.extend(["", f"Selected {name} by highest measured neural validation Recall@20.",
                  f"Selected epoch {settings['best'][name]['epoch']} of a cap of {settings['max_epochs']}."])
    report = "\n".join(lines)
    print(report)
    if args.readme:
        original = (ROOT / "README.md").read_text(encoding="utf-8-sig")
        before, rest = original.split("## Validation results", 1)
        after = rest.split("## Files", 1)[1]
        (ROOT / "README_measured.md").write_text(
            before + "## Validation results\n\n" + report + "\n\n## Files" + after, encoding="utf-8")
