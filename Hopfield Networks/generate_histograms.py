"""
CLI entrypoint to reproduce the four required histograms.

Examples:
  # Generate all four figures (default seeds/tasks)
  python generate_histograms.py --all

  # Generate a single instance
  python generate_histograms.py --N 10 --seed 50 --M 5 --instance-id Instance_10_A
"""

from __future__ import annotations

import argparse
import numpy as np

# This imports the simplified function from the file you just modified
from hopfield_tsp import histoGeneration


DEFAULT_TASKS = [
    {"N": 10, "seed": 50,  "id": "Instance_10_A"},
    {"N": 10, "seed": 200, "id": "Instance_10_B"},
    {"N": 50, "seed": 300, "id": "Instance_50_A"},
    {"N": 50, "seed": 400, "id": "Instance_50_B"},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Run the 4 default instances.")
    ap.add_argument("--N", type=int, default=None, help="Number of cities (single run mode).")
    ap.add_argument("--M", type=int, default=5, help="Number of Hopfield runs per instance.")
    ap.add_argument("--seed", type=int, default=None, help="Master seed for histoGeneration (single run mode).")
    ap.add_argument("--instance-id", type=str, default=None, help="Instance label used in filenames.")
    
    args = ap.parse_args()

    if args.all:
        tasks = DEFAULT_TASKS
    else:
        if args.N is None or args.seed is None or args.instance_id is None:
            raise SystemExit("Single-run mode requires --N, --seed, and --instance-id (or use --all).")
        tasks = [{"N": args.N, "seed": args.seed, "id": args.instance_id}]

    print("Starting generation...")
    
    for t in tasks:
        # Call the original simpler signature
        histoGeneration(
            N=t["N"],
            M=args.M,
            seed=t["seed"],
            instance_id=t["id"]
        )

    print("Done.")


if __name__ == "__main__":
    main()