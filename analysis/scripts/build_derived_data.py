from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_utils import build_all_datasets, compute_quality_checks, repo_root, write_extraction_log


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    root = repo_root()
    derived_dir = root / "analysis" / "derived"
    results_dir = root / "analysis" / "results"

    summary_df, trajectory_df, point_df, warnings = build_all_datasets()
    quality_df = compute_quality_checks(summary_df, point_df)

    outputs: dict[Path, pd.DataFrame] = {
        derived_dir / "run_level_summary.csv": summary_df,
        derived_dir / "run_trajectories_long.csv": trajectory_df,
        derived_dir / "proposed_points_long.csv": point_df,
        results_dir / "data_quality_checks.csv": quality_df,
    }

    for path, frame in outputs.items():
        ensure_parent(path)
        frame.to_csv(path, index=False)

    log_path = results_dir / "extraction_log.txt"
    ensure_parent(log_path)
    write_extraction_log(log_path, summary_df, trajectory_df, point_df, warnings)

    print("Wrote derived datasets:")
    for path in outputs:
        print(f"- {path.relative_to(root).as_posix()}")
    print(f"- {log_path.relative_to(root).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())