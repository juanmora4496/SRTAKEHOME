"""
CLI entrypoint to reproduce the four required histograms.

Examples:
  # Generate all four figures (default schedule and seeds)
  python generate_histograms.py --all

  # Generate single instance with DEFAULT schedule
  python generate_histograms.py --N 10 --seed 50 --M 5 --instance-id Instance_10_A

  # Generate single instance with CUSTOM schedule using np.linspace syntax
  python generate_histograms.py --N 10 --seed 50 --M 5 --instance-id Instance_10_A --schedule "np.linspace(0.5, 0.1, 20)"
"""

from __future__ import annotations

import argparse
import sys
import numpy as np

# This imports the function from the file you just modified
from hopfield_tsp_anneal import histoGeneration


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
    ap.add_argument("--schedule", type=str, default=None, 
                    help="Optional: A numpy linspace string command (e.g. 'np.linspace(0.5, 0.01, 100)'). "
                         "If omitted, defaults to np.linspace(0.16, 0.02, 50).")
    
    args = ap.parse_args()

    # --- Schedule Parsing Logic ---
    if args.schedule:
        try:
            # We allow the user to input a string like "np.linspace(0.5, 0.1, 10)"
            # We create a safe dictionary for eval to restrict what can be run
            allowed_names = {"np": np, "numpy": np}
            
            # Evaluate the string. 
            # NOTE: using eval() on CLI input is acceptable for local scientific scripts, 
            # but generally risky in web/public facing apps.
            schedule = eval(args.schedule, {"__builtins__": {}}, allowed_names)
            
            # Ensure the result is actually a numpy array
            if not isinstance(schedule, np.ndarray):
                raise ValueError("Result of schedule expression must be a numpy array.")
                
            print(f"Using Custom Schedule from '{args.schedule}' ({len(schedule)} steps): {schedule}")
            
        except Exception as e:
            print(f"Error parsing schedule string: {e}")
            print("Ensure format matches: \"np.linspace(start, stop, num)\"")
            sys.exit(1)
    else:
        # Default: Linear cooling from 0.16 to 0.02 over 50 steps
        schedule = np.linspace(0.16, 0.02, 50)
        print(f"Using Default Linear Schedule ({len(schedule)} steps): 0.16 -> 0.02")

    # --- Task Setup ---
    if args.all:
        tasks = DEFAULT_TASKS
    else:
        if args.N is None or args.seed is None or args.instance_id is None:
            raise SystemExit("Single-run mode requires --N, --seed, and --instance-id (or use --all).")
        tasks = [{"N": args.N, "seed": args.seed, "id": args.instance_id}]

    print("Starting comparative generation (Standard vs Annealed)...")
    
    for t in tasks:
        # Call the updated signature which requires the annealing_schedule
        histoGeneration(
            annealing_schedule=schedule,
            N=t["N"],
            M=args.M,
            seed=t["seed"],
            instance_id=t["id"]
        )

    print("Done. All files generated.")


if __name__ == "__main__":
    main()