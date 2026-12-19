"""Run a local training queue for the saved selections in series 01–03."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART_SEEDS = {
    "01_cpu_selection": [17, 42, 101],
    "02_hypotheses": [17, 42, 101],
    "03_followups": [202, 303, 404],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PART_SEEDS, required=True)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    experiment = ROOT / "experiments" / args.part
    groups = json.loads((experiment / "experiment_groups.json").read_text(encoding="utf-8"))
    methods = args.methods or list(dict.fromkeys(method for group in groups.values() for method in group))
    seeds = args.seeds or PART_SEEDS[args.part]
    tasks = []
    for seed in seeds:
        for method in methods:
            selection = experiment / "selections" / f"{method}__s{seed}.json"
            if not selection.is_file():
                parser.error(f"Missing selection: {selection}")
            tasks.append((method, seed, selection))

    if args.dry_run:
        print(json.dumps({"count": len(tasks), "tasks": [(m, s) for m, s, _ in tasks]}, indent=2))
        return

    args.output.mkdir(parents=True, exist_ok=True)
    args.local.mkdir(parents=True, exist_ok=True)
    log_dir = args.output / "logs"
    train = experiment / "code" / "train.py"
    report = experiment / "code" / "report.py"
    environment = dict(os.environ, USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
    lock_path = experiment / ".training.lock"

    # A queue owns one experiment even when its output directory differs.
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A training queue is already running for {args.part}.") from None
        log_dir.mkdir(exist_ok=True)
        for method, seed, selection in tasks:
            command = [
                sys.executable, str(train),
                "--selection", str(selection), "--seed", str(seed),
                "--persistent", str(args.output.resolve()), "--local", str(args.local.resolve()),
            ]
            if args.pilot:
                command.append("--pilot")
            print(f"START {method} seed={seed}", flush=True)
            with (log_dir / f"{method}_s{seed}.log").open("a", encoding="utf-8") as stream:
                result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"Failed: {method} seed={seed}. Inspect {log_dir}; repeat command to resume.")
            print(f"COMPLETE {method} seed={seed}", flush=True)
            subprocess.run(
                [sys.executable, str(report), "--output", str(args.output)],
                env=environment,
                check=True,
            )


if __name__ == "__main__":
    main()
