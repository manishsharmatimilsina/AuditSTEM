"""Sparse image observations, detection and annotation-relative evaluation.

Only ``run_analysis`` acts as the retrospective observation broker: it reads a
recorded source image, applies the requested mask, and passes masked values to
the detector. Detection functions never receive hidden image intensities.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def read_image(path):
    """Read a supported grayscale image without silently rescaling bit depth."""
    with Image.open(path) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Images larger than 20 million pixels are not supported.")
        if np.asarray(source).dtype.itemsize > 1:
            raise ValueError("This model accepts 8-bit images; native higher-bit-depth calibration is not implemented.")
        image = np.asarray(source.convert("L"), dtype=np.uint8).copy()
    if image.ndim != 2 or min(image.shape) < 16:
        raise ValueError("A grayscale image of at least 16 x 16 pixels is required.")
    return image


def load_annotations(path, shape):
    """Decode class-0 YOLO boxes to original-image (x, y) target centers."""
    if path is None:
        return None
    rows = []
    height, width = shape
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError("Expected YOLO annotation rows: class x y width height.")
        label, x, y, w, h = map(float, values)
        if label != 0 or not all(0 <= v <= 1 for v in (x, y, w, h)):
            raise ValueError("Only normalized class-0 YOLO boxes are supported.")
        rows.append((x * width, y * height))
    return np.asarray(rows, dtype=np.float32).reshape(-1, 2)


def generate_mask(shape, fraction, seed=125):
    """Exact-count uniform sampling; same seed yields nested sampling budgets."""
    if len(shape) != 2 or not 0 < float(fraction) <= 1:
        raise ValueError("Sampling fraction must be greater than 0 and at most 1.")
    total = int(np.prod(shape))
    count = min(total, max(1, int(round(total * float(fraction)))))
    indices = np.random.default_rng(int(seed)).permutation(total)
    mask = np.zeros(total, dtype=bool)
    mask[indices[:count]] = True
    return mask.reshape(shape)


def adaptive_mask(scores, mask, total, rng, rank="strongest", radius=10, explore=0.25):
    """Add observations up to ``total`` from current scores and mask only.

    Most new pixels form disks around candidate defects; the ``explore`` share,
    and anything left when candidates run out, is spent uniformly at random so
    predicted-clean areas are still inspected. Never sees labels or hidden values.
    """
    new = int(total) - int(mask.sum())
    target = new - int(round(new * explore))
    mask = mask.copy()
    peaks = extract_detections(scores, 0.3, 6, 4000)
    if rank == "ambiguous":
        peaks.sort(key=lambda p: abs(p["score"] - 0.9))
    height, width = mask.shape
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = yy**2 + xx**2 <= radius * radius
    for peak in peaks:
        if target <= 0:
            break
        y, x = int(peak["y"]) + yy[disk], int(peak["x"]) + xx[disk]
        inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        y, x = y[inside], x[inside]
        free = ~mask[y, x]
        y, x = y[free][:target], x[free][:target]
        mask[y, x] = True
        target -= len(y)
    free = np.flatnonzero(~mask)
    mask.flat[rng.choice(free, int(total) - int(mask.sum()), replace=False)] = True
    return mask


def interpolate_observations(observed, mask):
    """Nearest-neighbor fill followed by smoothing, preserving measured values."""
    if not np.any(mask):
        raise ValueError("At least one observation is required.")
    if np.all(mask):
        return observed.astype(np.float32, copy=True)
    indices = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    filled = observed[tuple(indices)].astype(np.float32)
    smooth = ndimage.gaussian_filter(filled, sigma=0.8)
    return np.where(mask, observed, smooth).astype(np.float32)


def classical_scores(observed, mask):
    """Untrained observed-neighborhood contrast baseline, not a defect expert.

    Computes weighted local statistics only from visible values. The result is
    a diagnostic score map and is not a calibrated defect probability.
    """
    support = np.asarray(mask, dtype=np.float32)
    values = np.where(mask, np.asarray(observed, dtype=np.float32), 0)
    means = []
    supports = []
    for sigma in (1.2, 4.0, 10.0):
        denominator = ndimage.gaussian_filter(support, sigma)
        means.append(ndimage.gaussian_filter(values, sigma) / np.maximum(denominator, 1e-6))
        supports.append(denominator)
    contrast = np.maximum(means[1] - means[0], 0)
    broad = np.maximum(means[2] - means[0], 0)
    signal = 0.65 * contrast + 0.35 * broad
    # Fixed scaling avoids normalization using a hidden complete test image.
    scores = np.clip(signal / 0.13, 0, 1)
    scores *= np.minimum(supports[1] / 0.03, 1)
    return ndimage.gaussian_filter(scores, 0.7).astype(np.float32)


def extract_detections(scores, threshold=0.3, radius=6, max_detections=2000):
    scores = np.asarray(scores, dtype=np.float32)
    if not 0 <= float(threshold) <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    radius = int(radius)
    maxima = ndimage.maximum_filter(scores, size=2 * radius + 1, mode="constant")
    candidates = (scores >= float(threshold)) & (scores == maxima)
    # One representative for flat connected plateaus.
    labeled, number = ndimage.label(candidates)
    detections = []
    for component_id, label_slice in enumerate(ndimage.find_objects(labeled), start=1):
        if label_slice is None:
            continue
        local = np.where(labeled[label_slice] == component_id, scores[label_slice], -np.inf)
        y, x = np.unravel_index(np.argmax(local), local.shape)
        y += label_slice[0].start
        x += label_slice[1].start
        detections.append({"x": float(x), "y": float(y), "score": float(scores[y, x])})
    detections.sort(key=lambda row: row["score"], reverse=True)
    return detections[:int(max_detections)]


def calculate_metrics(detections, targets, shape, tolerance=4):
    """One-to-one maximum-cardinality matching, then minimum distance.

    False-positive burden uses the complete original field area, never only
    the observed pixels. Empty truth is valid and distinct from absent truth.
    """
    if targets is None:
        return None
    targets = np.asarray(targets, dtype=np.float32).reshape(-1, 2)
    points = np.asarray([(p["x"], p["y"]) for p in detections], dtype=np.float32).reshape(-1, 2)
    distances = []
    matched_predictions = []
    matched_targets = []
    if len(points) and len(targets):
        matrix = cdist(points, targets)
        # Invalid match penalty exceeds any possible sum of valid distances.
        penalty = (min(len(points), len(targets)) + 1) * (float(tolerance) + 1)
        costs = np.where(matrix <= tolerance, matrix, penalty)
        pred_idx, truth_idx = linear_sum_assignment(costs)
        valid = matrix[pred_idx, truth_idx] <= tolerance
        matched_predictions = pred_idx[valid].astype(int).tolist()
        matched_targets = truth_idx[valid].astype(int).tolist()
        distances = matrix[pred_idx[valid], truth_idx[valid]].astype(float).tolist()
    tp = len(distances)
    fp = len(points) - tp
    fn = len(targets) - tp
    precision = tp / len(points) if len(points) else 0.0
    recall = tp / len(targets) if len(targets) else 0.0
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "annotation_count": len(targets), "prediction_count": len(points),
        "count_error": len(points) - len(targets),
        "count_absolute_error": abs(len(points) - len(targets)),
        "localization_error_pixels": float(np.mean(distances)) if distances else None,
        "false_positives_per_megapixel": fp / (int(np.prod(shape)) / 1_000_000),
        "matching_tolerance_pixels": float(tolerance),
        "area_denominator": "original_full_field_of_view",
        "matched_prediction_indices": matched_predictions,
        "matched_annotation_indices": matched_targets,
        "scope": "supplied_annotation_relative",
    }


def _render_observed(observed, mask):
    gray = np.uint8(np.clip(observed * 255, 0, 255))
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[~mask] = (24, 39, 59)
    return Image.fromarray(rgb)


def _write_artifacts(output_dir, observed, mask, detections, scores, reconstruction=None):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    image = _render_observed(observed, mask)
    path = directory / "observed.png"
    image.save(path)
    artifacts["observed"] = str(path.resolve())
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for detection in detections:
        x, y = detection["x"], detection["y"]
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(44, 221, 170), width=2)
    path = directory / "detections.png"
    overlay.save(path)
    artifacts["overlay"] = str(path.resolve())
    path = directory / "mask.png"
    Image.fromarray(np.uint8(mask) * 255).save(path)
    artifacts["mask"] = str(path.resolve())
    score_rgb = np.zeros((*scores.shape, 3), dtype=np.uint8)
    score_rgb[..., 0] = np.uint8(np.clip(scores * 255, 0, 255))
    score_rgb[..., 1] = np.uint8(np.clip(scores * 180, 0, 255))
    path = directory / "scores.png"
    Image.fromarray(score_rgb).save(path)
    artifacts["scores"] = str(path.resolve())
    if reconstruction is not None:
        path = directory / "reconstruction.png"
        Image.fromarray(np.uint8(np.clip(reconstruction * 255, 0, 255))).save(path)
        artifacts["reconstruction"] = str(path.resolve())
    path = directory / "detections.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["x", "y", "score"])
        writer.writeheader()
        writer.writerows(detections)
    artifacts["coordinates"] = str(path.resolve())
    return artifacts


def resolve_operating_point(metadata, method, fraction, threshold=None, nms_radius=None):
    """Resolve frozen method/budget settings without fitting on the current image."""
    fraction_key = str(float(fraction))
    point = metadata.get("operating_points", {}).get(method, {}).get(fraction_key, {})
    selected_threshold = point.get("threshold", metadata.get("thresholds_by_fraction", {}).get(fraction_key, metadata.get("threshold", .5)))
    nms_map = metadata.get("nms_radius_by_fraction", metadata.get("nms_by_fraction", {}))
    selected_nms = point.get("nms_radius", nms_map.get(fraction_key, metadata.get("nms_radius", 6)))
    return float(threshold if threshold is not None else selected_threshold), int(nms_radius if nms_radius is not None else selected_nms)


def run_analysis(image_path, output_dir, fraction=0.2, method="direct", seed=125,
                 checkpoint_path=None, annotations_path=None, threshold=None,
                 tolerance=4, nms_radius=None):
    """Run a real retrospective analysis and write inspectable artifacts.

    ``full`` always consumes 100% observations. ``reconstruction`` uses nearest
    interpolation plus smoothing. Checkpoint-free output is explicitly an
    untrained classical baseline; no defect accuracy is fabricated.
    """
    aliases = {"reconstruct_detect": "reconstruction", "reconstruct": "reconstruction",
               "full_reference": "full", "baseline": "direct"}
    method = aliases.get(method, method)
    if method not in {"direct", "reconstruction", "full", "adaptive"}:
        raise ValueError("Method must be direct, reconstruction, adaptive or full.")
    if method == "adaptive" and not checkpoint_path:
        raise ValueError("Adaptive acquisition needs a trained detector.")
    if method == "adaptive" and not 0.2 < float(fraction) < 1:
        raise ValueError("Adaptive acquisition starts from a 20% preview, so choose a budget above 20%.")
    start = time.perf_counter()
    image = read_image(image_path)
    effective_fraction = 1.0 if method == "full" else float(fraction)
    acquisition_rounds = None
    if method == "adaptive":
        from .learning import predict_scores
        policy = {"rank": "strongest", "radius": 10, "explore": 0.25}
        rng = np.random.default_rng([int(seed), 99])
        mask = generate_mask(image.shape, 0.2, seed)
        acquisition_rounds = [{"stage": "uniform preview", "measured_pixels": int(mask.sum())}]
        budgets = [b for b in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) if b < effective_fraction - 1e-9] + [effective_fraction]
        for budget in budgets:
            visible = np.where(mask, image.astype(np.float32) / 255.0, 0).astype(np.float32)
            current, _ = predict_scores(visible, mask, checkpoint_path)
            mask = adaptive_mask(current, mask, int(round(mask.size * budget)), rng, **policy)
            acquisition_rounds.append({"stage": "model-selected", "measured_pixels": int(mask.sum())})
    else:
        mask = generate_mask(image.shape, effective_fraction, seed)
    observed = np.where(mask, image.astype(np.float32) / 255.0, 0).astype(np.float32)
    reconstructed = interpolate_observations(observed, mask) if method == "reconstruction" else None
    detector_input = reconstructed if reconstructed is not None else observed
    if checkpoint_path:
        from .learning import predict_scores
        detector_path = Path(checkpoint_path)
        scores, model_metadata = None, None
        if method == "reconstruction":
            # A bundled detector may ship a companion trained on reconstructions.
            from .learning import checkpoint_metadata
            companion = checkpoint_metadata(checkpoint_path).get("reconstruction_companion")
            if companion:
                detector_path = detector_path.parent / Path(companion).name
        scores, model_metadata = predict_scores(detector_input, mask, detector_path)
        chosen_threshold, chosen_nms = resolve_operating_point(model_metadata, method, effective_fraction, threshold, nms_radius)
        model_name = model_metadata.get("model_name", "Trained mask-aware U-Net")
        trained = True
    else:
        detector_mask = np.ones_like(mask) if reconstructed is not None else mask
        scores = classical_scores(detector_input, detector_mask)
        chosen_threshold = float(threshold if threshold is not None else 0.25)
        model_name = "Untrained observed-neighborhood contrast baseline"
        model_metadata = {"training_status": "not_trained", "score_semantics": "uncalibrated contrast score"}
        trained = False
        chosen_nms = int(nms_radius if nms_radius is not None else 6)
    detections = extract_detections(scores, chosen_threshold, chosen_nms)
    scientific_latency_ms = (time.perf_counter() - start) * 1000
    targets = load_annotations(annotations_path, image.shape)
    metrics = calculate_metrics(detections, targets, image.shape, tolerance)
    artifacts = _write_artifacts(output_dir, observed, mask, detections, scores, reconstructed)
    result = {
        "method": method, "model_name": model_name, "trained": trained,
        "model_metadata": model_metadata, "detections": detections,
        "count": len(detections), "metrics": metrics, "artifacts": artifacts,
        "requested_fraction": effective_fraction, "observed_fraction": float(mask.mean()),
        "measured_pixels": int(mask.sum()), "total_pixels": int(mask.size),
        "acquisition_events": int(mask.sum()), "seed": int(seed),
        "acquisition_rounds": acquisition_rounds,
        "shape": list(image.shape), "threshold": chosen_threshold,
        "nms_radius": chosen_nms,
        "latency_ms": scientific_latency_ms,
        "reliability_status": "unvalidated_candidate_predictions",
        "mode": "benchmark" if targets is not None else "new_data",
        "candidate_limit": 2000,
        "detection_limit_reached": len(detections) == 2000,
        "limitations": [
            "Retrospective pixel masking does not establish physical dose or scan-time savings.",
            "Scores are not guaranteed probabilities and cannot bound missed defects.",
            "Reconstruction is a simple interpolation comparator, not FSHNet.",
        ],
    }
    if not trained:
        result["limitations"].append("This is an untrained image-contrast baseline, not a validated atomic-defect detector.")
    elif effective_fraction < 1 and model_metadata.get("input_modes") == ["full"]:
        result["reliability_status"] = "out_of_training_scope"
        result["limitations"].append("This checkpoint was trained only on full observations; sparse-input predictions are outside its training scope.")
    if method == "reconstruction" and model_metadata.get("ignores_unobserved_intensity_values"):
        result["limitations"].append("This direct-only checkpoint ignores imputed intensities; this run is not a reconstruction-trained comparator.")
    if result["detection_limit_reached"]:
        result["limitations"].append("Candidate output reached the 2000-location display limit; count is truncated.")
    result_path = Path(output_dir) / "result.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    result["artifacts"]["result"] = str(result_path.resolve())
    return result


def write_comparison_plot(results, output_path):
    """Plot actual completed results; never generate illustrative scores."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for method in sorted({row["method"] for row in results}):
        rows = sorted((r for r in results if r["method"] == method), key=lambda r: r["observed_fraction"])
        labelled = [r for r in rows if r.get("metrics") is not None]
        if labelled:
            axes[0].plot([r["observed_fraction"] * 100 for r in labelled],
                         [r["metrics"]["recall"] for r in labelled], "o-", label=method)
        axes[1].plot([r["observed_fraction"] * 100 for r in rows],
                     [r["latency_ms"] for r in rows], "o-", label=method)
    axes[0].set(xlabel="Original positions observed (%)", ylabel="Annotation-relative recall", ylim=(0, 1))
    axes[1].set(xlabel="Original positions observed (%)", ylabel="Scientific pipeline latency (ms)")
    for ax in axes:
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return str(path.resolve())
