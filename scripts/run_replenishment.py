"""CLI entrypoint for Stage 4 inventory replenishment recommendations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inventory.replenishment import (
    CLEANED_DATA_PATH,
    FUTURE_FORECASTS_PATH,
    RECOMMENDATIONS_PATH,
    SNAPSHOT_DATE,
    TEMPLATE_PATH,
    ReplenishmentInputError,
    compute_replenishment_recommendations,
)


def run_cli(
    input_path: Path = TEMPLATE_PATH,
    output_path: Path = RECOMMENDATIONS_PATH,
    history_path: Path = CLEANED_DATA_PATH,
    forecasts_path: Path = FUTURE_FORECASTS_PATH,
) -> int:
    """Execute replenishment pipeline when valid completed operational inputs exist."""
    if not input_path.exists():
        print(f"Error: Input file not found at {input_path}.", file=sys.stderr)
        return 1

    inputs_df = pd.read_csv(input_path)
    history_df = pd.read_csv(history_path)
    forecasts_df = pd.read_csv(forecasts_path)

    try:
        recommendations_df = compute_replenishment_recommendations(
            inputs_df=inputs_df,
            history_df=history_df,
            forecasts_df=forecasts_df,
            snapshot_date=SNAPSHOT_DATE,
            require_all_series=True,
        )
    except ReplenishmentInputError as exc:
        print(f"Replenishment halted — incomplete or invalid operational inputs: {exc}")
        print(
            "No recommendations file was generated. Populate a copy of "
            f"{TEMPLATE_PATH} with real operational values and pass --input <path>."
        )
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    recommendations_df.to_csv(output_path, index=False)
    print(
        f"Generated {len(recommendations_df):,} replenishment recommendations at {output_path}."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute store-item inventory replenishment recommendations."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=TEMPLATE_PATH,
        help="Path to completed operational inputs CSV (defaults to blank template).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RECOMMENDATIONS_PATH,
        help="Output CSV path when valid completed inputs are supplied.",
    )
    args = parser.parse_args()
    raise SystemExit(run_cli(input_path=args.input, output_path=args.output))


if __name__ == "__main__":
    main()
