"""Replot audited isolated-B results using the existing manuscript figure style."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_batch_composition_sweep import draw_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    if report.get("status") != "completed" or report.get("errors"):
        raise ValueError("Only a fully audited result may be plotted")
    if report.get("counts") != {"campaigns": 6, "conditions": 12,
                               "physical_groups": 223, "physical_windows": 669}:
        raise ValueError("Unexpected independent-process experiment coverage")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw_figures(report, args.output_dir)
    print(json.dumps({"status": "completed", "output": str(args.output_dir),
                      "plot_style": "unchanged plot_batch_composition_sweep.draw_figures"}))


if __name__ == "__main__":
    main()
