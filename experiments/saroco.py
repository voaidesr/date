"""Run SaRoCo through the existing DATE optimizer and document evaluator."""
import hashlib
import json
from pathlib import Path
import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve
import torch

from datasets import saroco
from simpletransformers.language_modeling import LanguageModelingModel
from simpletransformers.language_modeling.language_modeling_utils import DocumentDataset


def add_arguments(parser):
    parser.set_defaults(steps=5000, lowercase=0, resume=True)
    parser.add_argument("--text", choices=saroco.FIELDS, default="bodies")
    parser.add_argument("--train-text", choices=saroco.FIELDS)
    parser.add_argument("--masking", choices=["corrected", "fixed"], default="corrected")
    parser.add_argument("--mask-seed", type=int, default=42)
    parser.add_argument("--tokenizer", default=saroco.TOKENIZER)
    parser.add_argument("--test", action="store_true", help="Evaluate test only after final checkpoint")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-length", dest="seq_len", type=int, help="Total tokens including CLS and SEP")
    parser.add_argument("--lr", dest="max_lr", type=float)
    parser.add_argument("--eval-every", dest="eval_anomaly", type=int)
    parser.add_argument("--embedding-size", type=int, default=128)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--intermediate-size", type=int, default=1024)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)


def metrics(labels, scores):
    """Class 1 is satire and higher scores indicate greater anomaly."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    precision, recall, _ = precision_recall_curve(labels, scores, pos_label=1)
    return dict(auroc=auc(fpr, tpr), auprc=auc(recall, precision)), (fpr, tpr, recall, precision)


def plot(path, x, y, xlabel, ylabel):
    fig, ax = plt.subplots()
    ax.plot(x, y, marker="." if len(x) < 100 else None)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def report(root, split, model, groups, results):
    rows = [(index, label) for label in (0, 1) for index, _ in groups[label]]
    scores = pd.DataFrame(rows, columns=["index", "label"])
    scores["anomaly_score"] = 1 - model.document_scores.astype(np.float64)
    if not np.isfinite(scores.anomaly_score).all():
        raise ValueError("Non-finite document score")
    summary, (fpr, tpr, recall, precision) = metrics(scores.label, scores.anomaly_score)
    # Check DATE's inlier-oriented implementation against the exported orientation.
    np.testing.assert_allclose([summary["auroc"], summary["auprc"]],
                               [results["PL_RTD/roc_auc"], results["PL_RTD/pr_auc_out"]])
    scores.to_csv(root / f"{split}_scores.csv", index=False)
    plot(root / f"{split}_roc.png", fpr, tpr, "False positive rate", "True positive rate")
    plot(root / f"{split}_pr.png", recall, precision, "Recall", "Precision")
    fig, ax = plt.subplots()
    bins = np.histogram_bin_edges(scores.anomaly_score, bins=40)
    for label, name in enumerate(("Regular", "Satire")):
        ax.hist(scores.loc[scores.label == label, "anomaly_score"], bins=bins,
                alpha=0.6, label=name, density=True)
    ax.set(xlabel="Anomaly score", ylabel="Density")
    ax.legend()
    fig.savefig(root / f"{split}_distribution.png", bbox_inches="tight")
    plt.close(fig)

    for label, prefix in enumerate(("inlier", "outlier")):
        ids = getattr(model, f"{prefix}_current_data")[0].flatten()
        values = getattr(model, f"{prefix}_current_scores_pl")[0].flatten()
        valid = np.isfinite(values)
        tokens = model.tokenizer.convert_ids_to_tokens(ids[valid][:48].tolist())
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(range(len(tokens)), 1 - values[valid][:48])
        ax.set_xticks(range(len(tokens)), tokens, rotation=90)
        ax.set(xlabel=f"WordPiece • label {label}, row {groups[label][0][0]}", ylabel="Anomaly score")
        fig.savefig(root / f"{split}_tokens_{label}.png", bbox_inches="tight")
        plt.close(fig)
    return summary


def run(args, train_args, masks, sched_params):
    if args.contamination not in (0, 5, 10, 15):
        raise SystemExit("Use --contamination 0, 5, 10 or 15 (percent)")
    if args.smoke and args.test:
        raise SystemExit("Smoke runs use validation only")
    if not 3 <= args.seq_len <= 512 or min(args.steps, args.eval_anomaly, args.train_batch_size,
                                           args.eval_batch_size, args.anomaly_batch_size) < 1:
        raise SystemExit("Invalid length, steps, evaluation interval or batch size")
    if args.random_generator not in (0, 1) or args.lowercase or args.replace_tokens:
        raise SystemExit("SaRoCo requires cased text, clean scoring and random_generator 0 or 1")
    if args.max_lr <= 0 or min(args.rtd_loss_weight, args.rmd_loss_weight) < 0:
        raise SystemExit("Invalid learning rate or loss weights")
    if args.attention_heads <= 0 or any(size % args.attention_heads for size in
                                        (args.disc_hid_size, args.gen_hid_size)):
        raise SystemExit("Both hidden sizes must be divisible by the number of attention heads")
    for key in ("generator_config", "discriminator_config"):
        train_args[key].update(embedding_size=args.embedding_size, num_attention_heads=args.attention_heads,
                               intermediate_size=args.intermediate_size)
    train_args.update(max_grad_norm=args.max_grad_norm, adam_epsilon=args.adam_epsilon)
    args.train_text = args.train_text or args.text
    saroco.prepare()
    train, missing_train = saroco.load_split("train", args.train_text)
    if not train[0]:
        raise SystemExit("SaRoCo has no regular training headlines. Use --train-text bodies.")
    validation, missing_val = saroco.load_split("validation", args.text)
    if args.smoke:
        validation = {label: rows[:4] for label, rows in validation.items()}
    for seed in args.seeds or [args.seed]:
        if not 1 <= seed < 2**32:
            raise SystemExit("Seed must be between 1 and 4294967295")
        rows = saroco.training_rows(train, args.contamination, seed, args.smoke)
        steps = 2 if args.smoke else args.steps
        config = dict(dataset_revision=saroco.REVISION, tokenizer=args.tokenizer,
                      tokenizer_revision=saroco.TOKENIZER_REVISION if args.tokenizer == saroco.TOKENIZER else None,
                      text=args.text,
                      train_text=args.train_text, masking=args.masking, mask_seed=args.mask_seed,
                      masks=args.masks, mask_fraction=args.mask_prob / 100, max_length=args.seq_len,
                      steps=steps, smoke=args.smoke, contamination=args.contamination,
                      learning_rate=args.max_lr, scheduler=sched_params, warmup=args.warmup,
                      weight_decay=args.weight_decay, optimizer=args.optimizer,
                      max_grad_norm=args.max_grad_norm, adam_epsilon=args.adam_epsilon,
                      embedding_size=args.embedding_size, attention_heads=args.attention_heads,
                      intermediate_size=args.intermediate_size, layers=args.disc_hid_layers,
                      hidden_size=args.disc_hid_size, dropout=args.disc_drop,
                      generator_layers=args.gen_hid_layers, generator_size=args.gen_hid_size,
                      random_generator=args.random_generator, rtd_weight=args.rtd_loss_weight,
                      rmd_weight=args.rmd_loss_weight, mlm_weight=args.mlm_loss_weight,
                      mlm_lr_ratio=args.mlm_lr_ratio, train_just_generator=args.train_just_generator,
                      train_batch=args.train_batch_size,
                      eval_batch=args.eval_batch_size, score_batch=args.anomaly_batch_size,
                      eval_every=args.eval_anomaly, cpu=args.cpu)
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
        name = f"{args.train_text}-{args.text}-{args.masking}-c{int(args.contamination)}-{key}"
        root = Path(args.output) / "saroco" / name / str(seed)
        root.mkdir(parents=True, exist_ok=True)
        print(f"Output directory {root}", flush=True)
        if (root / "result.json").exists() and (not args.test or (root / "test.json").exists()):
            print("Already completed")
            continue
        regular = min(32, len(train[0])) if args.smoke else len(train[0])
        config.update(seed=seed, missing_train=missing_train, missing_validation=missing_val,
                      regular_training=regular, satire_training=len(rows) - regular)
        tokenizer = str(saroco.ROOT) if args.tokenizer == saroco.TOKENIZER else args.tokenizer
        settings = dict(train_args, tokenizer_name=tokenizer, do_lower_case=False,
                        stride=(args.seq_len - 2) / args.seq_len, max_steps=steps,
                        manual_seed=seed, masking=args.masking, mask_seed=args.mask_seed,
                        mask_fraction=args.mask_prob / 100, token_weighted=True,
                        evaluate_during_training_steps=args.eval_anomaly,
                        checkpoint=True, resume=True, record_losses=True, silent=True,
                        skip_empty_documents=True,
                        tensorboard_dir=None, extract_scores=0, output_dir=str(root / "model"))
        model = LanguageModelingModel("electra", None, masks=masks, args=settings, use_cuda=not args.cpu)
        config.update(vocab_size=len(model.tokenizer), special_ids=sorted(model.tokenizer.all_special_ids),
                      torch_version=torch.__version__, device=str(model.device))
        signal.signal(signal.SIGINT, lambda *_: setattr(model, "stop_requested", True))
        signal.signal(signal.SIGTERM, lambda *_: setattr(model, "stop_requested", True))
        if not (root / "result.json").exists():
            training = DocumentDataset(model.tokenizer, model.args, texts(rows))
            if training.skipped:
                raise ValueError("Training rows without eligible tokens affect contamination ratios")
            datasets, valid_rows, skipped = evaluation_data(model, validation)
            config.update(validation_skipped=skipped,
                          validation_counts={label: len(items) for label, items in valid_rows.items()})
            (root / "config.json").write_text(json.dumps(config, indent=2))
            model.train_model_anomaly(training, eval_file=datasets[0], eval_file_outlier=datasets[1],
                                      show_running_loss=False, sched_params=sched_params)
            losses = pd.DataFrame(model.training_losses)
            history = pd.DataFrame(model.evaluations)
            plot(root / "training_loss.png", losses.step, losses.loss, "Step", "Training loss")
            plot(root / "validation_auroc.png", history.step, history["PL_RTD/roc_auc"],
                 "Step", "Validation AUROC")
            if not hasattr(model, "document_scores"):
                model.eval_model_document(*datasets)
            summary = report(root, "validation", model, valid_rows, model.evaluations[-1])
            summary.update(step=steps, seconds=float(history.seconds.iloc[-1]), seed=seed)
            (root / "result.json").write_text(json.dumps(summary, indent=2))
        if args.test:
            # Load the saved final weights even when testing in a fresh process.
            state = torch.load(root / "model" / "pytorch_model.bin", map_location="cpu", weights_only=True)
            model.model.load_state_dict(state)
            test, missing = saroco.load_split("test", args.text)
            datasets, test_rows, skipped = evaluation_data(model, test)
            results = model.eval_model_document(*datasets)
            summary = report(root, "test", model, test_rows, results)
            summary.update(step=steps, seed=seed, missing=missing, skipped=skipped)
            (root / "test.json").write_text(json.dumps(summary, indent=2))
            print(f"Test AUROC {summary['auroc']:.2%} | AUPRC {summary['auprc']:.2%}", flush=True)


def texts(rows):
    return [text for _, text in rows]


def evaluation_data(model, groups):
    datasets, retained, skipped = [], {}, {}
    for label, rows in groups.items():
        dataset = DocumentDataset(model.tokenizer, model.args, texts(rows))
        excluded = set(dataset.skipped)
        skipped[label] = [rows[i][0] for i in dataset.skipped]
        retained[label] = [row for i, row in enumerate(rows) if i not in excluded]
        if not retained[label]:
            raise ValueError(f"No eligible documents for label {label}")
        datasets.append(dataset)
    return datasets, retained, skipped
