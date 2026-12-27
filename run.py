import argparse
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

CLASSES = {"ag": "business sci sports world".split(), "20ng": "comp rec sci misc pol rel".split()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=CLASSES)
    parser.add_argument("--normal")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    classes = CLASSES[args.dataset]
    if args.normal and args.normal not in classes:
        parser.error(f"choose from {classes}")
    base = args.output / ("smoke" if args.smoke else "full") / args.dataset
    env = dict(os.environ, PYTHONPATH=str(Path("simpletransformers").resolve()))
    for normal in ([args.normal] if args.normal else classes):
        for seed in args.seeds:
            root = base / normal / str(seed)
            root.mkdir(parents=True, exist_ok=True)
            if args.resume and (root / "result.csv").exists():
                continue
            if not args.resume:
                (root / "result.csv").unlink(missing_ok=True)
                (root / "checkpoint.pt").unlink(missing_ok=True)
            command = [sys.executable, "-u", "experiments/train_ag.py", "--dataset", args.dataset,
                       "--subset", str(classes.index(normal) + 1), "--seed", str(seed),
                       "--output", str(args.output)]
            for flag in ("smoke", "cpu", "resume"):
                if getattr(args, flag):
                    command.append("--" + flag)
            print("Running", normal, seed, flush=True)
            with (root / "train.log").open("a" if args.resume else "w") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
                for line in process.stdout:
                    log.write(line.decode())
                    log.flush()
                    if b"DATE step=" in line or b"Completed " in line:
                        print(line.decode().strip(), flush=True)
                if process.wait():
                    sys.exit(f"Failed. See {root / 'train.log'}")
    rows = pd.concat([pd.read_csv(path) for path in sorted(base.glob("*/*/result.csv"))])
    rows.to_csv(base / "classes.csv", index=False)
    metrics = ["PL_RTD/roc_auc", "PL_RTD/pr_auc_in", "PL_RTD/pr_auc_out"]
    means = rows.groupby("normal")[metrics].mean()
    means.loc["macro"] = means.mean()
    means["seeds"] = rows.groupby("normal").size()
    means.loc["macro", "seeds"] = len(rows)
    means.to_csv(base / "aggregate.csv")
    print(means)


if __name__ == "__main__":
    main()
