"""Small CPU/GPU trainable mask-aware U-Net with explicit split provenance."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

from .engine import (calculate_metrics, extract_detections, generate_mask,
                     interpolate_observations, load_annotations, read_image)


def torch_available():
    return importlib.util.find_spec("torch") is not None


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for model training; install the project's ML dependencies.") from exc
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    return torch


def _build_model(channels=(16, 32, 64), architecture="unet_v1"):
    torch = _torch()
    nn = torch.nn
    if architecture not in {"unet_v1", "normalized_unet_v2"}:
        raise ValueError("Unsupported checkpoint architecture version.")

    class MaskNormalizedFeatures(nn.Module):
        """Observed-only local sufficient statistics, without intensity supervision."""
        def __init__(self):
            super().__init__()
            for name, sigma in (("small", 1.0), ("wide", 3.0)):
                radius = int(np.ceil(3 * sigma))
                coordinate = torch.arange(-radius, radius + 1, dtype=torch.float32)
                kernel = torch.exp(-coordinate.square() / (2 * sigma * sigma))
                kernel = kernel / kernel.sum()
                self.register_buffer(name + "_kernel", kernel.reshape(1, 1, 1, -1).repeat(3, 1, 1, 1))

        def smooth(self, moments, kernel):
            radius = kernel.shape[-1] // 2
            value = nn.functional.conv2d(moments, kernel, padding=(0, radius), groups=3)
            return nn.functional.conv2d(value, kernel.transpose(-1, -2), padding=(radius, 0), groups=3)

        def forward(self, inputs):
            mask = inputs[:, 1:2].clamp(0, 1)
            raw = inputs[:, 0:1] * mask
            moments = torch.cat((raw, mask, raw.square()), dim=1)
            small = self.smooth(moments, self.small_kernel)
            wide = self.smooth(moments, self.wide_kernel)
            mean_small = small[:, 0:1] / small[:, 1:2].clamp_min(1e-4)
            mean_wide = wide[:, 0:1] / wide[:, 1:2].clamp_min(1e-4)
            variance = wide[:, 2:3] / wide[:, 1:2].clamp_min(1e-4) - mean_wide.square()
            standard_deviation = variance.clamp_min(1e-6).sqrt()
            return torch.cat((raw, mask, mean_small, mean_wide, standard_deviation, small[:, 1:2]), dim=1)

    def block(in_channels, out_channels):
        return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(),
                             nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU())

    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            a, b, c = channels
            self.frontend = MaskNormalizedFeatures() if architecture == "normalized_unet_v2" else nn.Identity()
            self.enc1 = block(6 if architecture == "normalized_unet_v2" else 2, a)
            self.enc2 = block(a, b)
            self.bottleneck = block(b, c)
            self.pool = nn.MaxPool2d(2)
            self.dec2 = block(c + b, b)
            self.dec1 = block(b + a, a)
            self.head = nn.Conv2d(a, 1, 1)

        def forward(self, x):
            x = self.frontend(x)
            first = self.enc1(x)
            second = self.enc2(self.pool(first))
            center = self.bottleneck(self.pool(second))
            up = nn.functional.interpolate(center, size=second.shape[-2:], mode="bilinear", align_corners=False)
            up = self.dec2(torch.cat((up, second), dim=1))
            up = nn.functional.interpolate(up, size=first.shape[-2:], mode="bilinear", align_corners=False)
            return self.head(self.dec1(torch.cat((up, first), dim=1)))

    return SmallUNet()


def make_target(shape, points, sigma=2):
    target = np.zeros(shape, dtype=np.float32)
    radius = int(np.ceil(3 * sigma))
    for x, y in points:
        x, y = float(x), float(y)
        ix, iy = int(round(x)), int(round(y))
        left, right = max(0, ix - radius), min(shape[1], ix + radius + 1)
        top, bottom = max(0, iy - radius), min(shape[0], iy + radius + 1)
        if left < right and top < bottom:
            yy, xx = np.mgrid[top:bottom, left:right]
            gaussian = np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * sigma * sigma))
            target[top:bottom, left:right] = np.maximum(target[top:bottom, left:right], gaussian)
    return np.clip(target, 0, 1).astype(np.float32)


@lru_cache(maxsize=4)
def _cached_model(path_string, modified_ns):
    torch = _torch()
    # Our checkpoints contain tensors and primitive metadata, never executable model objects.
    checkpoint = torch.load(path_string, map_location="cpu", weights_only=True)
    model = _model_from_checkpoint(checkpoint)
    model.eval()
    return model, checkpoint["metadata"]


def _model_from_checkpoint(checkpoint):
    torch = _torch()
    architecture = checkpoint.get("architecture", checkpoint.get("metadata", {}).get("architecture_version", "unet_v1"))
    if architecture == "probability_ensemble_v1":
        members = checkpoint.get("members", [])
        if not 2 <= len(members) <= 4:
            raise ValueError("A probability ensemble requires2to4 declared members.")
        if any(member.get("architecture") == "probability_ensemble_v1" for member in members):
            raise ValueError("Nested ensembles are not supported.")

        class ProbabilityEnsemble(torch.nn.Module):
            returns_probabilities = True

            def __init__(self):
                super().__init__()
                self.members = torch.nn.ModuleList([_model_from_checkpoint(member) for member in members])

            def forward(self, inputs):
                mask = inputs[:, 1:2].clamp(0, 1)
                measured = torch.cat((inputs[:, 0:1] * mask, mask), dim=1)
                return torch.stack([member(measured).sigmoid() for member in self.members], dim=0).mean(dim=0)

        return ProbabilityEnsemble()
    model = _build_model(tuple(checkpoint["channels"]), architecture=architecture)
    model.load_state_dict(checkpoint["state_dict"])
    return model


def create_probability_ensemble(checkpoint_paths, output_path, tta_rotations=(0, 1, 2, 3), metadata=None):
    """Bundle fixed equal-weight direct detectors; calibration is a separate step."""
    torch = _torch()
    paths = [Path(path) for path in checkpoint_paths]
    if not 2 <= len(paths) <= 4:
        raise ValueError("Supply2to4 member checkpoints.")
    members = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    if any(member.get("architecture") == "probability_ensemble_v1" for member in members):
        raise ValueError("Nested ensembles are not supported.")
    for member in members:
        member.setdefault("architecture", member.get("metadata", {}).get("architecture_version", "unet_v1"))
    top = {
        "model_name": "Equal-weight direct detector ensemble",
        "architecture_version": "probability_ensemble_v1", "ensemble_size": len(members),
        "tta_rotations": list(tta_rotations), "input_modes": ["masked", "full"],
        "supported_methods": ["direct", "full"], "ignores_unobserved_intensity_values": True,
        "threshold": .9, "threshold_selection": "requires_development_calibration",
        "training_status": "fixed_member_weights_ensemble_requires_calibration",
        "source_checkpoint_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
        "source_model_names": [m.get("metadata", {}).get("model_name", "unnamed") for m in members],
        "score_semantics": "mean uncalibrated sigmoid scores across fixed model members and declared orientations",
        "training_ids": sorted(set().union(*(set(m.get("metadata", {}).get("training_ids", [])) for m in members))),
        "test_ids_used": [], "confirmation_ids_used": [],
    }
    top.update(metadata or {})
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"architecture": "probability_ensemble_v1", "members": members, "metadata": top}, path)
    return str(path.resolve())


def checkpoint_metadata(checkpoint_path):
    path = Path(checkpoint_path).resolve()
    return dict(_cached_model(str(path), path.stat().st_mtime_ns)[1])


def predict_scores(observed, mask, checkpoint_path, tta_rotations=None):
    torch = _torch()
    path = Path(checkpoint_path).resolve()
    model, metadata = _cached_model(str(path), path.stat().st_mtime_ns)
    observed = np.asarray(observed, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    rotations = [int(k) for k in (metadata.get("tta_rotations", [0]) if tta_rotations is None else tta_rotations)]
    if not rotations or any(k not in (0, 1, 2, 3) for k in rotations):
        raise ValueError("TTA rotations must be a nonempty list containing only0,1,2,3.")
    predictions = np.zeros(observed.shape, dtype=np.float32)
    for k in rotations:
        rotated_observations = np.ascontiguousarray(np.rot90(observed, k))
        rotated_mask = np.ascontiguousarray(np.rot90(mask, k))
        scores = _predict_array(model, rotated_observations, rotated_mask, torch)
        predictions += np.rot90(scores, -k)
    predictions /= len(rotations)
    returned_metadata = dict(metadata)
    returned_metadata["inference_tta_rotations"] = rotations
    returned_metadata["tta_reuses_same_observations"] = True
    returned_metadata["member_forwards_per_field"] = len(rotations) * int(metadata.get("ensemble_size", 1))
    return predictions.astype(np.float32), returned_metadata


def _predict_array(model, observed, mask, torch):
    """Single-orientation model inference; no checkpoint reload or recursive TTA."""
    if observed.size <= 2_000_000:
        tensor = torch.from_numpy(np.stack((observed, mask))[None])
        with torch.inference_mode():
            value = model(tensor)
            scores = (value if getattr(model, "returns_probabilities", False) else value.sigmoid())[0, 0].numpy()
    else:
        # Bounded-memory inference for larger uploads. Halo pixels are already
        # observed data, not additional acquisitions; only center outputs count.
        height, width = observed.shape
        scores = np.zeros(observed.shape, dtype=np.float32)
        tile, halo = 256, 32
        with torch.inference_mode():
            for top in range(0, height, tile):
                for left in range(0, width, tile):
                    bottom, right = min(top + tile, height), min(left + tile, width)
                    y0, y1 = max(0, top - halo), min(height, bottom + halo)
                    x0, x1 = max(0, left - halo), min(width, right + halo)
                    tensor = torch.from_numpy(np.stack((observed[y0:y1, x0:x1], mask[y0:y1, x0:x1]))[None])
                    value = model(tensor)
                    patch = (value if getattr(model, "returns_probabilities", False) else value.sigmoid())[0, 0].numpy()
                    scores[top:bottom, left:right] = patch[top-y0:bottom-y0, left-x0:right-x0]
    return scores.astype(np.float32)


def train_model(data_root, split_path, output_dir, epochs=3, steps_per_epoch=30,
                batch_size=4, patch_size=128, progress_callback=None,
                seed=1252026, validation_images=3, channels=(16, 32, 64),
                warmup_epochs=None, learning_rate=0.001):
    """Train a real model on training IDs only and tune on validation IDs.

    The compact initial training recipe is suitable for a CPU smoke model;
    dataset-scale scientific claims require longer runs and complete evaluation.
    Shared weights see both direct and interpolated training inputs, making the
    delivered comparison a controlled shared-detector experiment.
    """
    torch = _torch()
    epochs, steps_per_epoch = int(epochs), int(steps_per_epoch)
    batch_size, patch_size = int(batch_size), int(patch_size)
    warmup_epochs = max(1, epochs // 3) if warmup_epochs is None else int(warmup_epochs)
    if not 0 <= warmup_epochs <= epochs:
        raise ValueError("Warm-up epochs must be between zero and the total epochs.")
    if not 0 < float(learning_rate) <= 0.1:
        raise ValueError("Learning rate must be greater than zero and at most 0.1.")
    if not 1 <= epochs <= 200 or not 1 <= steps_per_epoch <= 2000:
        raise ValueError("Epochs and steps must be within supported bounds.")
    if not 1 <= batch_size <= 32 or not 32 <= patch_size <= 512:
        raise ValueError("Batch size must be 1-32 and patch size 32-512.")
    root, directory = Path(data_root), Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    train_ids = split.get("train_ids", [])
    val_ids = split.get("validation_ids", [])
    test_ids = split.get("test_ids", [])
    groups = [set(train_ids), set(val_ids), set(test_ids)]
    if not train_ids or not val_ids or any(groups[a] & groups[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("Training and validation IDs are required and all splits must be disjoint.")
    rng = np.random.default_rng(int(seed))
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=0.0001)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.0], device=device))
    history = []
    start = time.perf_counter()

    @lru_cache(maxsize=8)
    def frame(frame_id):
        image = read_image(root / "image" / f"{frame_id}.png")
        points = load_annotations(root / "bbox" / f"{frame_id}.txt", image.shape)
        return image.astype(np.float32) / 255.0, points, make_target(image.shape, points)

    def report(payload):
        if progress_callback:
            progress_callback(payload)

    model.train()
    for epoch in range(epochs):
        losses = []
        for step in range(steps_per_epoch):
            inputs, targets = [], []
            for _ in range(batch_size):
                frame_id = int(rng.choice(train_ids))
                image, points, target = frame(frame_id)
                height, width = image.shape
                size = min(patch_size, height, width)
                if len(points) and rng.random() < 0.5:
                    x, y = points[int(rng.integers(len(points)))]
                    left = int(np.clip(x - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, width - size))
                    top = int(np.clip(y - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, height - size))
                else:
                    left, top = int(rng.integers(width - size + 1)), int(rng.integers(height - size + 1))
                fraction = 1.0 if epoch < int(warmup_epochs) else float(rng.choice([0.05, 0.1, 0.2, 0.4, 1.0]))
                whole_mask = generate_mask(image.shape, fraction, int(rng.integers(2**31)))
                region = (slice(top, top + size), slice(left, left + size))
                mask = whole_mask[region]
                observation = np.where(mask, image[region], 0)
                # Half of incomplete examples teach the shared detector to use interpolated inputs.
                if fraction < 1 and rng.random() < 0.5:
                    observation = interpolate_observations(observation, mask)
                heatmap = target[region].copy()
                rotations = int(rng.integers(4))
                observation, mask, heatmap = [np.rot90(a, rotations).copy() for a in (observation, mask, heatmap)]
                if rng.random() < 0.5:
                    observation, mask, heatmap = [np.fliplr(a).copy() for a in (observation, mask, heatmap)]
                inputs.append(np.stack((observation, mask.astype(np.float32))))
                targets.append(heatmap[None])
            x = torch.from_numpy(np.stack(inputs)).to(device)
            y = torch.from_numpy(np.stack(targets)).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            probability = logits.sigmoid()
            intersection = (probability * y).sum(dim=(1, 2, 3))
            dice = 1 - ((2 * intersection + 1) / (probability.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)).mean()
            loss = 0.5 * bce(logits, y) + 0.5 * dice
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if step == 0 or (step + 1) % 5 == 0 or step + 1 == steps_per_epoch:
                report({"phase": "training", "epoch": epoch + 1, "epochs": epochs,
                        "step": step + 1, "steps_per_epoch": steps_per_epoch,
                        "loss": losses[-1], "progress": (epoch * steps_per_epoch + step + 1) / (epochs * steps_per_epoch + 1)})
        history.append({"epoch": epoch + 1, "mean_loss": float(np.mean(losses))})
        (directory / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if epoch + 1 == int(warmup_epochs):
            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "channels": list(channels),
                "metadata": {"model_name": "Full-observation U-Net warm-up checkpoint",
                             "training_status": "warmup_uncalibrated", "threshold": 0.2,
                             "epochs": epoch + 1, "training_ids": list(train_ids),
                             "test_ids_used": [], "input_modes": ["full"],
                             "score_semantics": "uncalibrated sigmoid scores"},
            }, directory / "warmup-model.pt")

    model = model.to("cpu").eval()
    validation_records = []
    # Validation IDs, never test IDs. Explicitly report if using a small pilot subset.
    selected_val = list(val_ids)[:max(1, int(validation_images))]
    score_sets = []
    for frame_id in selected_val:
        image, points, _ = frame(int(frame_id))
        for fraction in (0.2, 1.0):
            mask = generate_mask(image.shape, fraction, int(seed) + int(frame_id))
            observed = np.where(mask, image, 0).astype(np.float32)
            with torch.inference_mode():
                tensor = torch.from_numpy(np.stack((observed, mask.astype(np.float32)))[None])
                scores = model(tensor).sigmoid()[0, 0].numpy()
            score_sets.append((frame_id, fraction, scores, points, image.shape))
        report({"phase": "validation", "frame_id": int(frame_id), "progress": 0.99})
    thresholds = np.unique(np.concatenate(([0.1, 0.25, 0.5, 0.75, 0.9],
                          np.quantile(np.concatenate([a[2].ravel()[::20] for a in score_sets]), [0.5, 0.8, 0.9, 0.95, 0.98, 0.995]))))
    best_threshold, best_f1 = 0.5, -1.0
    threshold_records = []
    for threshold in thresholds:
        rows = []
        for _, fraction, scores, points, shape in score_sets:
            metrics = calculate_metrics(extract_detections(scores, float(threshold)), points, shape)
            rows.append(metrics)
        mean_f1 = float(np.mean([m["f1"] for m in rows]))
        threshold_records.append({"threshold": float(threshold), "mean_f1": mean_f1,
                                  "mean_recall": float(np.mean([m["recall"] for m in rows])),
                                  "mean_false_positives_per_megapixel": float(np.mean([m["false_positives_per_megapixel"] for m in rows]))})
        if mean_f1 > best_f1:
            best_threshold, best_f1 = float(threshold), mean_f1
    for frame_id, fraction, scores, points, shape in score_sets:
        metrics = calculate_metrics(extract_detections(scores, best_threshold), points, shape)
        validation_records.append({"frame_id": int(frame_id), "fraction": fraction, "metrics": metrics})
    metadata = {
        "model_name": "Shared mask-aware U-Net (trained direct and interpolation inputs)",
        "training_status": "trained_pilot", "threshold": best_threshold,
        "threshold_selection": "maximum_mean_validation_F1_on_declared_pilot_subset",
        "threshold_qualification": "Not the proposed 10-FP/MP scientific operating point; full calibration remains required.",
        "epochs": epochs, "steps_per_epoch": steps_per_epoch, "batch_size": batch_size,
        "full_observation_warmup_epochs": int(warmup_epochs),
        "learning_rate": float(learning_rate),
        "patch_size": patch_size, "seed": int(seed), "training_ids": list(train_ids),
        "validation_ids_used": selected_val, "test_ids_used": [],
        "dataset_revision": split.get("dataset_revision"),
        "grouping_limitation": split.get("acquisition_or_specimen_independence", "Unknown acquisition grouping"),
        "input_modes": ["masked", "interpolated_with_original_mask", "full"],
        "score_semantics": "uncalibrated sigmoid scores",
        "training_seconds": time.perf_counter() - start,
        "device": str(device), "architecture_channels": list(channels),
    }
    checkpoint_path = directory / "model.pt"
    torch.save({"state_dict": model.state_dict(), "channels": list(channels), "metadata": metadata}, checkpoint_path)
    result = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "metadata": metadata, "history": history,
        "validation_metrics": validation_records,
        "threshold_search": threshold_records,
    }
    (directory / "training-result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    report({"phase": "complete", "progress": 1.0, "checkpoint_path": str(checkpoint_path.resolve())})
    return result
