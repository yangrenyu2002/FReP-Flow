#!/usr/bin/env python3
import argparse
import hashlib
import json
import os

import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_class_list(path):
    with open(path, "r", encoding="utf-8") as handle:
        classes = [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]
    if not classes:
        raise ValueError(f"Class list is empty: {path}")
    if len(classes) != len(set(classes)):
        raise ValueError(f"Class list contains duplicates: {path}")
    return classes


def classes_from_result(result):
    if result.get("selected_classes"):
        return result["selected_classes"]
    return list(result["fid_per_class"].keys())


def validate_classes(baseline, ours, class_list_path):
    baseline_classes = classes_from_result(baseline)
    ours_classes = classes_from_result(ours)
    classes = load_class_list(class_list_path) if class_list_path else baseline_classes

    if set(baseline_classes) != set(ours_classes):
        only_baseline = sorted(set(baseline_classes) - set(ours_classes))
        only_ours = sorted(set(ours_classes) - set(baseline_classes))
        raise ValueError(
            "Result class sets differ. "
            f"Only baseline: {only_baseline[:5]}; only ours: {only_ours[:5]}"
        )
    missing = [
        name
        for name in classes
        if name not in baseline["fid_per_class"]
        or name not in baseline["kid_per_class"]
        or name not in ours["fid_per_class"]
        or name not in ours["kid_per_class"]
    ]
    if missing:
        raise ValueError(f"Classes missing per-class metrics: {missing[:10]}")
    if set(classes) != set(baseline_classes):
        raise ValueError("Class list must exactly match the classes stored in both result files")
    return classes


def metric_values(result, classes, metric):
    if metric == "FIDc":
        return np.asarray([result["fid_per_class"][name] for name in classes], dtype=np.float64)
    return np.asarray([result["kid_per_class"][name]["mean"] for name in classes], dtype=np.float64)


def paired_bootstrap(baseline, ours, indices):
    baseline_means = baseline[indices].mean(axis=1)
    ours_means = ours[indices].mean(axis=1)
    deltas = baseline_means - ours_means
    relative = np.divide(
        deltas * 100.0,
        baseline_means,
        out=np.full_like(deltas, np.nan),
        where=baseline_means != 0,
    )
    baseline_mean = float(baseline.mean())
    ours_mean = float(ours.mean())
    delta_mean = baseline_mean - ours_mean
    return {
        "baseline_mean": baseline_mean,
        "ours_mean": ours_mean,
        "delta_mean": delta_mean,
        "bootstrap_delta_ci95": [float(value) for value in np.percentile(deltas, [2.5, 97.5])],
        "relative_improvement_percent": float(delta_mean / baseline_mean * 100.0),
        "bootstrap_relative_improvement_ci95": [
            float(value) for value in np.nanpercentile(relative, [2.5, 97.5])
        ],
        "bootstrap_support_improvement": float(np.mean(deltas > 0)),
        "classes_improved": int(np.sum(ours < baseline)),
        "classes_tied": int(np.sum(ours == baseline)),
        "classes_worse": int(np.sum(ours > baseline)),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paired class-level bootstrap for matched CellFlux evaluation results."
    )
    parser.add_argument("--baseline", required=True, help="Baseline evaluation JSON")
    parser.add_argument("--ours", required=True, help="Proposed-model evaluation JSON")
    parser.add_argument("--output", required=True, help="Output JSON")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--class_list_path", default=None)
    parser.add_argument("--num_bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_bootstrap < 1:
        raise ValueError("num_bootstrap must be positive")

    baseline = load_json(args.baseline)
    ours = load_json(args.ours)
    classes = validate_classes(baseline, ours, args.class_list_path)
    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(classes), size=(args.num_bootstrap, len(classes)))

    result = {
        "dataset": args.dataset,
        "protocol": "fixed matched classes; paired class-level bootstrap; lower is better",
        "note": (
            "bootstrap_support_improvement is the fraction of bootstrap resamples with "
            "baseline minus ours greater than zero; it is not a formal p-value"
        ),
        "num_classes": len(classes),
        "seed": args.seed,
        "num_bootstrap": args.num_bootstrap,
        "classes": classes,
        "FIDc": paired_bootstrap(
            metric_values(baseline, classes, "FIDc"),
            metric_values(ours, classes, "FIDc"),
            indices,
        ),
        "KIDc": paired_bootstrap(
            metric_values(baseline, classes, "KIDc"),
            metric_values(ours, classes, "KIDc"),
            indices,
        ),
        "provenance": {
            "baseline_path": os.path.normpath(args.baseline),
            "baseline_sha256": sha256_file(args.baseline),
            "ours_path": os.path.normpath(args.ours),
            "ours_sha256": sha256_file(args.ours),
            "class_list_path": os.path.normpath(args.class_list_path) if args.class_list_path else None,
            "class_list_sha256": sha256_file(args.class_list_path) if args.class_list_path else None,
            "numpy_version": np.__version__,
        },
    }

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(f"Saved paired bootstrap results to {args.output}")


if __name__ == "__main__":
    main()
