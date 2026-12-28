import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys

import pandas as pd
import torch

CLASSES = {"20ng": "comp rec sci misc pol rel".split(), "ag": "business sci sports world".split()}
METRICS = ["PL_RTD/roc_auc", "PL_RTD/pr_auc_in", "PL_RTD/pr_auc_out"]


def summarize(base):
    tables = []
    for dataset in CLASSES:
        paths = [path for normal in CLASSES[dataset]
                 for path in sorted((base / dataset / normal).glob("*/result.csv"))]
        if not paths:
            continue
        rows = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        rows.to_csv(base / dataset / "classes.csv", index=False)
        groups = rows.groupby("normal", sort=False)
        means = groups[METRICS].mean()
        means.loc["macro"] = means.mean()
        means["seeds"] = groups.size()
        means.loc["macro", "seeds"] = len(rows)
        means.to_csv(base / dataset / "aggregate.csv")
        table = means.drop("macro").reset_index()
        table.insert(0, "dataset", dataset)
        table["date_auroc_percent"] = 100 * table[METRICS[0]]
        tables.append(table)
    if tables:
        results = pd.concat(tables, ignore_index=True)
        results.to_csv(base / "table2.csv", index=False)
        return results[["dataset", "normal", "date_auroc_percent"]]


def main():
    if sys.argv[1:2] == ["saroco"]:
        os.chdir(Path(__file__).resolve().parent)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path.cwd()), str(Path("simpletransformers").resolve())]))
        command = [sys.executable, "-u", "experiments/train_ag.py", "--dataset", "saroco", *sys.argv[2:]]
        raise SystemExit(subprocess.call(command, env=env))

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", choices=[*CLASSES, "saroco"])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--agnews", action="store_true")
    selection.add_argument("--new20", action="store_true")
    parser.add_argument("--normal")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--smoke", action="store_true", help="Run two updates per selected class")
    parser.add_argument("--steps", type=int, help="Limit optimizer updates per class instead of training for 20 epochs")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume unfinished runs (default)")
    args = parser.parse_args()
    if args.dataset and (args.all or args.agnews or args.new20):
        parser.error("select one dataset option")
    dataset = args.dataset or ("ag" if args.agnews else "20ng" if args.new20 else None)
    if not dataset and not (args.all or args.smoke):
        parser.error("select --all, --agnews, --new20 or --smoke")
    if args.normal and (not dataset or args.normal not in CLASSES[dataset]):
        parser.error("--normal requires one dataset and a valid class")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")

    os.chdir(Path(__file__).resolve().parent)
    datasets = [dataset] if dataset else list(CLASSES)
    mode = "smoke" if args.smoke else "full" if not args.steps else f"steps-{args.steps}"
    base = args.output / mode
    env = dict(os.environ, PYTHONPATH=str(Path("simpletransformers").resolve()))
    cpu = args.cpu or not torch.cuda.is_available()
    results = None
    for name in datasets:
        for index, normal in enumerate(CLASSES[name], 1):
            if args.normal and normal != args.normal:
                continue
            for seed in args.seeds:
                root = base / name / normal / str(seed)
                if (root / "result.csv").exists():
                    print(f"Skipping completed {name} {normal} seed {seed}")
                    continue
                command = [sys.executable, "-u", "experiments/train_ag.py", "--dataset", name,
                           "--subset", str(index), "--seed", str(seed), "--output", str(args.output),
                           "--resume"]
                if args.steps:
                    command.extend(["--steps", str(args.steps)])
                if args.smoke:
                    command.append("--smoke")
                if cpu:
                    command.append("--cpu")
                print(f"Running {name} {normal} seed {seed}", flush=True)
                with subprocess.Popen(command, env=env) as process:
                    try:
                        status = process.wait()
                    except KeyboardInterrupt:
                        process.send_signal(signal.SIGINT)
                        process.wait()
                        status = 130
                if status:
                    if status == 130:
                        print("Interrupted. Repeat the command to resume.")
                    raise SystemExit(status)
                results = summarize(base)
    if results is None:
        results = summarize(base)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
