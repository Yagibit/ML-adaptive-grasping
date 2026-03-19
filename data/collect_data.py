from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.run_sim import DEFAULT_XML_PATH, GripperSimulation

DATASET_COLUMNS = [
    "trial_id",
    "finger_target",
    "finger_position_final",
    "object_mass",
    "object_height",
    "object_half_size",
    "object_friction",
    "disturbance_force",
    "object_lateral_offset",
    "contact_count_mean",
    "contact_count_max",
    "total_contact_count_mean",
    "object_speed_mean",
    "object_speed_final",
    "object_peak_height",
    "object_reference_height",
    "object_lift_delta",
    "object_slip_max",
    "object_slip_final",
    "success",
    "optimal_finger_target",
    "has_feasible_grasp",
    "target_minus_optimal",
]

SUMMARY_COLUMNS = [
    "trial_id",
    "object_mass",
    "object_height",
    "object_half_size",
    "object_friction",
    "disturbance_force",
    "object_lateral_offset",
    "success_rate",
    "optimal_finger_target",
    "num_successful_targets",
    "targets_per_trial",
]


def _write_csv(path: Path, rows: List[Dict[str, float]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def _build_trial_targets(rng: np.random.Generator, targets_per_trial: int) -> np.ndarray:
    base = np.linspace(0.0, 0.032, num=targets_per_trial)
    jitter = rng.normal(loc=0.0, scale=0.001, size=targets_per_trial)
    targets = np.clip(base + jitter, 0.0, 0.032)
    return np.sort(targets)


def collect_dataset(
    xml_path: Path,
    output_csv: Path,
    summary_csv: Path,
    num_trials: int,
    targets_per_trial: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    sim = GripperSimulation(xml_path)

    dataset_rows: List[Dict[str, float]] = []
    summary_rows: List[Dict[str, float]] = []

    for trial_id in range(num_trials):
        object_mass = float(rng.uniform(0.03, 0.19))
        object_half_size = float(rng.uniform(0.007, 0.013))
        object_height = float(object_half_size + rng.uniform(0.001, 0.015))
        object_friction = float(rng.uniform(0.45, 1.2))
        disturbance_force = float(rng.uniform(0.8, 3.2))
        object_lateral_offset = float(rng.uniform(-0.01, 0.01))

        trial_targets = _build_trial_targets(rng, targets_per_trial)

        trial_rows: List[Dict[str, float]] = []
        for finger_target in trial_targets:
            row = sim.run_grasp_trial(
                finger_target=float(finger_target),
                object_mass=object_mass,
                object_height=object_height,
                object_half_size=object_half_size,
                object_friction=object_friction,
                perturb_force=disturbance_force,
                object_lateral_offset=object_lateral_offset,
            )
            row["trial_id"] = trial_id
            trial_rows.append(row)

        successful_targets = [r["finger_target"] for r in trial_rows if int(r["success"]) == 1]
        feasible = len(successful_targets) > 0
        optimal_target = float(min(successful_targets)) if feasible else math.nan

        for row in trial_rows:
            row["optimal_finger_target"] = optimal_target
            row["has_feasible_grasp"] = int(feasible)
            if feasible:
                row["target_minus_optimal"] = float(row["finger_target"] - optimal_target)
            else:
                row["target_minus_optimal"] = math.nan
            dataset_rows.append(row)

        summary_rows.append(
            {
                "trial_id": trial_id,
                "object_mass": object_mass,
                "object_height": object_height,
                "object_half_size": object_half_size,
                "object_friction": object_friction,
                "disturbance_force": disturbance_force,
                "object_lateral_offset": object_lateral_offset,
                "success_rate": float(mean([int(r["success"]) for r in trial_rows])),
                "optimal_finger_target": optimal_target,
                "num_successful_targets": int(len(successful_targets)),
                "targets_per_trial": targets_per_trial,
            }
        )

        if trial_id % 20 == 0 or trial_id == num_trials - 1:
            trial_success_mean = float(mean([int(r["success"]) for r in trial_rows]))
            print(
                f"trial={trial_id:04d}/{num_trials - 1:04d} "
                f"mass={object_mass:.3f}kg size={object_half_size:.3f}m friction={object_friction:.2f} "
                f"force={disturbance_force:.2f}N "
                f"success_rate={trial_success_mean:.2f}"
            )

    _write_csv(output_csv, dataset_rows, DATASET_COLUMNS)
    _write_csv(summary_csv, summary_rows, SUMMARY_COLUMNS)

    overall_success_rate = float(mean([int(row["success"]) for row in dataset_rows]))
    feasible_ratio = float(mean([int(row["has_feasible_grasp"]) for row in dataset_rows]))

    print(f"Saved dataset: {output_csv}")
    print(f"Saved trial summary: {summary_csv}")
    print(f"samples={len(dataset_rows)} trials={num_trials} targets_per_trial={targets_per_trial}")
    print(f"overall_success_rate={overall_success_rate:.3f} feasible_trial_ratio={feasible_ratio:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect MuJoCo grasp dataset for supervised learning.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH, help="Path to MuJoCo XML asset")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "grip_dataset.csv",
        help="Output CSV path for sample-level dataset",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=PROJECT_ROOT / "data" / "grip_trial_summary.csv",
        help="Output CSV path for trial-level summary",
    )
    parser.add_argument("--num-trials", type=int, default=250, help="Number of object-condition trials")
    parser.add_argument("--targets-per-trial", type=int, default=8, help="Finger targets tested in each trial")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collect_dataset(
        xml_path=args.xml,
        output_csv=args.output,
        summary_csv=args.summary_output,
        num_trials=args.num_trials,
        targets_per_trial=args.targets_per_trial,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
