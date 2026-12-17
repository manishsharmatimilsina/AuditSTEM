"""Locked image-level benchmark evaluation with no threshold fitting."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .engine import (calculate_metrics, extract_detections, generate_mask,
                     interpolate_observations, load_annotations, read_image, resolve_operating_point)
from .learning import predict_scores


def evaluate_model(data_root, split_path, checkpoint_path, output_dir,
                   split_name="test", fractions=(0.2, 0.4), seeds=(125,),
                   progress_callback=None, methods=("direct", "reconstruction"),
                   allow_confirmation=False):
    """Evaluate a fixed checkpoint/threshold; write actual metrics and plots.

    Includes direct and simple interpolation conditions at each sparse budget
    and one full-observation reference. All conditions use the same detector.
    No threshold or model setting is fitted by this function.
    """
    root, directory = Path(data_root), Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    if split_name == "test" and "consumed_baseline_test_ids" in split and not allow_confirmation:
        raise ValueError("Fresh confirmation is reserved; freeze the selected pipeline and pass allow_confirmation=True explicitly.")
    key = {"train": "train_ids", "validation": "validation_ids", "test": "test_ids"}.get(split_name)
    if key is None:
        raise ValueError("Split must be train, validation or test.")
    ids = split.get(key, [])
    if not ids:
        raise ValueError("The selected split has no images.")
    fractions = sorted(set(float(f) for f in fractions))
    if any(not 0 < f < 1 for f in fractions):
        raise ValueError("Sparse fractions must be between0and1; the full reference is added automatically.")
    checkpoint = Path(checkpoint_path)
    fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    # Synthetic warm-up primes model loading without using any test pixels.
    _, metadata = predict_scores(np.zeros((64, 64), dtype=np.float32),
                                 np.ones((64, 64), dtype=bool), checkpoint)
    threshold = float(metadata.get("threshold", 0.5))
    if any(method not in ("direct", "reconstruction") for method in methods):
        raise ValueError("Sparse methods must be direct or reconstruction.")
    conditions = [(method, f) for f in fractions for method in methods]
    conditions.append(("full", 1.0))
    plan = {"split_name": split_name, "image_ids": ids, "seeds": list(seeds),
            "conditions": [{"method": m, "fraction": f} for m, f in conditions],
            "checkpoint_sha256": fingerprint, "threshold": threshold,
            "operating_points": [{"method": m, "fraction": f,
                                  "threshold": resolve_operating_point(metadata,m,f)[0],
                                  "nms_radius": resolve_operating_point(metadata,m,f)[1]} for m,f in conditions],
            "threshold_selection": metadata.get("threshold_selection"),
            "status": "locked_before_evaluation"}
    (directory / "locked-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    rows, coordinate_rows = [], []
    start = time.perf_counter()
    total = len(ids) * len(seeds) * len(conditions)
    for frame_id in ids:
        image = read_image(root / "image" / f"{frame_id}.png")
        truth = load_annotations(root / "bbox" / f"{frame_id}.txt", image.shape)
        for seed in seeds:
            for method, fraction in conditions:
                timer = time.perf_counter()
                mask = generate_mask(image.shape, fraction, seed)
                observed = np.where(mask, image.astype(np.float32) / 255.0, 0)
                inputs = interpolate_observations(observed, mask) if method == "reconstruction" else observed
                scores, _ = predict_scores(inputs, mask, checkpoint)
                selected_threshold, selected_nms = resolve_operating_point(metadata,method,fraction)
                detections = extract_detections(scores, selected_threshold, selected_nms)
                latency_ms = (time.perf_counter() - timer) * 1000
                metrics = calculate_metrics(detections, truth, image.shape)
                metrics.pop("matched_prediction_indices", None)
                metrics.pop("matched_annotation_indices", None)
                rows.append({"frame_id": int(frame_id), "seed": int(seed), "method": method,
                             "fraction": fraction, "observed_fraction": float(mask.mean()),
                             "measured_pixels": int(mask.sum()), "total_pixels": int(mask.size),
                             "threshold": selected_threshold, "nms_radius": selected_nms,
                             "latency_ms": latency_ms, "metrics": metrics})
                coordinate_rows.extend({"frame_id": frame_id, "seed": seed, "method": method,
                                        "fraction": fraction, **d} for d in detections)
                if progress_callback:
                    progress_callback({"phase": "evaluation", "frame_id": int(frame_id),
                                       "method": method, "fraction": fraction,
                                       "completed": len(rows), "total": total,
                                       "progress": len(rows) / total})
        # Preserve partial, clearly unfinished results for recovery/debugging.
        (directory / "partial-results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["fraction"])].append(row)
    aggregate = []
    for (method, fraction), group in sorted(grouped.items()):
        tp = sum(r["metrics"]["true_positives"] for r in group)
        fp = sum(r["metrics"]["false_positives"] for r in group)
        fn = sum(r["metrics"]["false_negatives"] for r in group)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        aggregate.append({
            "method": method, "fraction": fraction, "images": len(ids),
            "mask_seeds_per_image": len(seeds), "runs": len(group),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "micro_precision": precision, "micro_recall": recall,
            "micro_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "macro_precision": float(np.mean([r["metrics"]["precision"] for r in group])),
            "macro_recall": float(np.mean([r["metrics"]["recall"] for r in group])),
            "macro_f1": float(np.mean([r["metrics"]["f1"] for r in group])),
            "false_positives_per_megapixel": fp / (sum(r["total_pixels"] for r in group) / 1_000_000),
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in group])),
            "median_latency_ms": float(np.median([r["latency_ms"] for r in group])),
        })
    report = {
        "status": "completed", "plan": plan, "model_metadata": metadata,
        "dataset_revision": split.get("dataset_revision"),
        "grouping": split.get("acquisition_or_specimen_independence"),
        "matching_tolerance_pixels": 4,
        "threshold_tuned_during_evaluation": False,
        "aggregate": aggregate, "cases": rows,
        "elapsed_seconds": time.perf_counter() - start,
        "timing_scope": "Mask generation, optional interpolation, reused-model inference and point extraction; excludes file I/O, model loading, annotation matching and report generation.",
        "limitations": [
            "Performance is relative to supplied annotations, not independently adjudicated physical defects.",
            "Image-level holdout does not prove acquisition/session/specimen independence.",
            "Only the declared single mask seed was evaluated when seeds=[125].",
            "Operating points are frozen from development calibration; no threshold is fitted on the evaluated images.",
            "Interpolation is a simple comparator, not FSHNet or a strong learned reconstruction baseline.",
            "Retrospective masking does not establish physical dose, damage or scan-time reduction.",
            "The first benchmark fixes an initial result; subsequent model changes require a fresh independent test.",
        ],
        "artifacts": {},
    }
    add_image_bootstrap(report)
    report["artifacts"].update(_write_plots(aggregate, directory))
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    _write_csv(directory / "cases.csv", [{**{k: v for k, v in r.items() if k != "metrics"}, **r["metrics"]} for r in rows])
    _write_csv(directory / "aggregate.csv", aggregate)
    _write_csv(directory / "coordinates.csv", coordinate_rows)
    return report


def add_image_bootstrap(report, resamples=1000, seed=1252026):
    """Summarize fixed results using paired source-image bootstrap draws.

    Recomputes micro metrics from resampled per-image TP/FP/FN counts. All
    methods use exactly the same sampled image IDs in every bootstrap draw.
    This does not modify predictions, thresholds, weights or test conditions.
    """
    ids = list(report["plan"]["image_ids"])
    draws = np.random.default_rng(int(seed)).integers(0, len(ids), size=(int(resamples), len(ids)))
    distributions = {}
    for row in report["aggregate"]:
        method, fraction = row["method"], row["fraction"]
        by_image = []
        for frame_id in ids:
            cases = [r["metrics"] for r in report["cases"]
                     if r["frame_id"] == frame_id and r["method"] == method and r["fraction"] == fraction]
            if not cases:
                raise ValueError("Paired bootstrap requires every condition for every image.")
            # Keep repeated masks within their source-image cluster.
            by_image.append([sum(c[k] for c in cases) for k in ("true_positives", "false_positives", "false_negatives")])
        counts = np.asarray(by_image, dtype=np.float64)[draws].sum(axis=1)
        tp, fp, fn = counts.T
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
        f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) != 0)
        distributions[(method, fraction)] = (precision, recall, f1)
        for name, values in zip(("precision", "recall", "f1"), (precision, recall, f1)):
            low, high = np.quantile(values, [0.025, 0.975])
            row[f"{name}_ci95_low"] = float(low)
            row[f"{name}_ci95_high"] = float(high)
    paired = None
    if ("direct", 0.4) in distributions and ("reconstruction", 0.4) in distributions:
        difference = distributions[("direct", 0.4)][2] - distributions[("reconstruction", 0.4)][2]
        direct = next(r for r in report["aggregate"] if r["method"] == "direct" and r["fraction"] == 0.4)
        reconstruction = next(r for r in report["aggregate"] if r["method"] == "reconstruction" and r["fraction"] == 0.4)
        paired = {"comparison": "direct_minus_interpolation_at_40_percent",
                  "metric": "micro_f1", "difference": direct["micro_f1"] - reconstruction["micro_f1"],
                  "ci95_low": float(np.quantile(difference, 0.025)),
                  "ci95_high": float(np.quantile(difference, 0.975))}
    report["image_bootstrap"] = {
        "resamples": int(resamples), "seed": int(seed), "confidence_level": 0.95,
        "method": "paired_image_cluster_percentile_bootstrap_of_micro_metrics",
        "resampling_unit": "numbered_source_image", "number_of_units": len(ids),
        "same_image_draws_across_conditions": True,
        "paired_f1_difference_40_percent": paired,
        "qualification": "Conditional on numbered images as resampling units; unrecorded acquisition correlations, training variability and additional mask-seed variability are not captured.",
    }
    return report


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_plots(aggregate, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    runtime, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for method in sorted({r["method"] for r in aggregate}):
        group = sorted([r for r in aggregate if r["method"] == method], key=lambda r: r["fraction"])
        for ax, metric, title in zip(axes, ["micro_precision", "micro_recall", "micro_f1"], ["Precision", "Recall", "F1"]):
            line = ax.plot([r["fraction"] * 100 for r in group], [r[metric] for r in group], "o-", label=method)[0]
            ci_name = metric.removeprefix("micro_")
            if all(f"{ci_name}_ci95_low" in r for r in group):
                ax.vlines([r["fraction"] * 100 for r in group],
                          [r[f"{ci_name}_ci95_low"] for r in group],
                          [r[f"{ci_name}_ci95_high"] for r in group], alpha=0.5, color=line.get_color())
            ax.set(xlabel="Original positions observed (%)", ylabel=title, ylim=(0, 1))
            ax.grid(alpha=0.2)
        axis.plot([r["fraction"] * 100 for r in group], [r["median_latency_ms"] for r in group], "o-", label=method)
    axes[0].legend()
    fig.suptitle("Initial locked image holdout: fixed validation-selected threshold")
    axis.set(xlabel="Original positions observed (%)", ylabel="Median scientific pipeline time (ms)")
    axis.grid(alpha=0.2)
    axis.legend()
    comparison = directory / "comparison.png"
    timing = directory / "runtime.png"
    fig.savefig(comparison, dpi=150)
    runtime.savefig(timing, dpi=150)
    plt.close(fig)
    plt.close(runtime)
    return {"comparison": str(comparison.resolve()), "runtime": str(timing.resolve())}
