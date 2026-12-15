"""CLI entrypoint for Stage 3 forecast error analysis and visualizations."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.error_analysis import run_error_analysis


def main() -> None:
    """Execute Stage 3 forecast error analysis and print summary."""
    result = run_error_analysis()
    overall = result["tables"]["overall"].iloc[0]
    print(f"Analyzed {result['n_predictions']:,} historical backtest predictions.")
    print(
        f"Overall: MAE={overall['mae']:.6f}, RMSE={overall['rmse']:.6f}, "
        f"WAPE={overall['wape']:.6f}%, Bias={overall['forecast_bias']:+.6f}"
    )
    print("Generated CSVs:")
    for path in result["csv_outputs"].values():
        print(f" - {path}")
    print(f"Generated {len(result['figure_paths'])} figures in {result['figure_paths'][0].parent}")
    print(f"Generated report: {result['report_path']}")


if __name__ == "__main__":
    main()
