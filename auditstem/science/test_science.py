import shutil
import unittest
import uuid
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from .engine import (calculate_metrics, classical_scores, generate_mask,
                     interpolate_observations, read_image, run_analysis, extract_detections)
from .learning import torch_available, train_model
from .evaluation import add_image_bootstrap


@contextmanager
def work_directory():
    # Python 3.13's Windows mode0700 temp directories are inaccessible in some
    # sandbox identities. Use a unique, ordinary workspace-local directory.
    directory = Path(__file__).resolve().parent / (".test-" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


class ScientificContractTests(unittest.TestCase):
    def test_exact_nested_deterministic_budgets(self):
        low = generate_mask((20, 20), 0.1, 42)
        high = generate_mask((20, 20), 0.2, 42)
        self.assertEqual(int(low.sum()), 40)
        self.assertEqual(int(high.sum()), 80)
        self.assertTrue(np.all(~low | high))
        self.assertTrue(np.array_equal(low, generate_mask((20, 20), 0.1, 42)))

    def test_invalid_budgets_are_rejected(self):
        for fraction in (-0.1, 0, 1.1):
            with self.assertRaises(ValueError):
                generate_mask((20, 20), fraction)

    def test_hidden_pixels_cannot_change_detector(self):
        mask = generate_mask((32, 32), 0.2, 5)
        first = np.random.default_rng(1).random((32, 32)).astype(np.float32)
        second = first.copy()
        second[~mask] = 1 - second[~mask]
        a = np.where(mask, first, 0)
        b = np.where(mask, second, 0)
        np.testing.assert_array_equal(classical_scores(a, mask), classical_scores(b, mask))
        np.testing.assert_array_equal(classical_scores(first, mask), classical_scores(second, mask))
        np.testing.assert_array_equal(interpolate_observations(a, mask), interpolate_observations(b, mask))

    def test_adaptive_mask_spends_exact_budget_without_dropping_pixels(self):
        from auditstem.science.engine import adaptive_mask
        scores = np.random.default_rng(3).random((128, 128)).astype(np.float32)
        before = generate_mask(scores.shape, .2, 7)
        total = round(scores.size * .4)
        after = adaptive_mask(scores, before, total, np.random.default_rng(1))
        self.assertEqual(int(after.sum()), total)
        self.assertFalse(np.any(before & ~after))

    def test_matching_is_one_to_one_and_maximum_cardinality(self):
        predictions = [{"x": 1, "y": 0, "score": 0.9}, {"x": 0, "y": 0, "score": 0.8}]
        metrics = calculate_metrics(predictions, np.array([[0, 0], [3, 0]]), (100, 100), tolerance=2)
        self.assertEqual(metrics["true_positives"], 2)
        duplicate = calculate_metrics(predictions, np.array([[0, 0]]), (100, 100), tolerance=2)
        self.assertEqual(duplicate["true_positives"], 1)
        self.assertEqual(duplicate["false_positives"], 1)
        self.assertEqual(duplicate["false_positives_per_megapixel"], 100)

    def test_unlabelled_accuracy_is_unavailable(self):
        with work_directory() as directory:
            image = Path(directory) / "input.png"
            Image.fromarray(np.random.default_rng(2).integers(0, 256, (32, 32), dtype=np.uint8)).save(image)
            result = run_analysis(image, Path(directory) / "output", 0.25, seed=42)
            self.assertIsNone(result["metrics"])
            self.assertFalse(result["trained"])
            self.assertEqual(result["measured_pixels"], 256)
            self.assertEqual(result["mode"], "new_data")
            self.assertTrue(Path(result["artifacts"]["overlay"]).exists())

    def test_full_reference_charges_every_position(self):
        with work_directory() as directory:
            image = Path(directory) / "input.png"
            Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(image)
            result = run_analysis(image, Path(directory) / "output", 0.1, method="full")
            self.assertEqual(result["observed_fraction"], 1.0)
            self.assertEqual(result["measured_pixels"], 1024)

    def test_native_higher_bit_depth_requires_explicit_preprocessing(self):
        with work_directory() as directory:
            image = directory / "native.tiff"
            Image.fromarray(np.full((32, 32), 4000, dtype=np.uint16)).save(image)
            with self.assertRaisesRegex(ValueError, "8-bit"):
                read_image(image)

    def test_annotations_cannot_change_detector_predictions(self):
        with work_directory() as directory:
            image = directory / "input.png"
            annotation = directory / "labels.txt"
            Image.fromarray(np.random.default_rng(8).integers(0, 256, (32, 32), dtype=np.uint8)).save(image)
            annotation.write_text("0 0.5 0.5 0.1 0.1\n")
            blind = run_analysis(image, directory / "blind", 0.2, seed=8)
            evaluated = run_analysis(image, directory / "evaluated", 0.2, seed=8,
                                     annotations_path=annotation)
            self.assertEqual(blind["detections"], evaluated["detections"])
            self.assertIsNone(blind["metrics"])
            self.assertIsNotNone(evaluated["metrics"])

    def test_empty_reference_is_not_unlabelled_data(self):
        detections = [{"x": 10, "y": 10, "score": 0.8}]
        self.assertIsNone(calculate_metrics(detections, None, (100, 100)))
        metric = calculate_metrics(detections, np.empty((0, 2)), (100, 100))
        self.assertEqual(metric["false_positives"], 1)
        self.assertEqual(metric["annotation_count"], 0)

    def test_flat_plateau_cannot_duplicate_an_enclosed_peak(self):
        scores = np.full((20, 20), 0.5, dtype=np.float32)
        scores[10, 10] = 0.9
        points = extract_detections(scores, threshold=0.4, radius=1)
        coordinates = [(p["x"], p["y"]) for p in points]
        self.assertEqual(len(coordinates), len(set(coordinates)))
        self.assertIn((10.0, 10.0), coordinates)

    def test_bootstrap_keeps_conditions_paired_by_image(self):
        report = {"plan": {"image_ids": [1, 2]}, "cases": [], "aggregate": []}
        for method in ("direct", "reconstruction"):
            report["aggregate"].append({"method": method, "fraction": 0.4, "micro_f1": 0.5})
            for frame_id, tp in ((1, 9), (2, 1)):
                report["cases"].append({"frame_id": frame_id, "method": method, "fraction": 0.4,
                    "metrics": {"true_positives": tp, "false_positives": 10-tp, "false_negatives": 10-tp}})
        add_image_bootstrap(report, resamples=100, seed=42)
        effect = report["image_bootstrap"]["paired_f1_difference_40_percent"]
        self.assertEqual(effect["difference"], 0)
        self.assertEqual(effect["ci95_low"], 0)
        self.assertEqual(effect["ci95_high"], 0)

    @unittest.skipUnless(torch_available(), "PyTorch optional dependency is absent")
    def test_training_checkpoint_roundtrip_never_reads_test_images(self):
        with work_directory() as directory:
            data = directory / "data"
            (data / "image").mkdir(parents=True)
            (data / "bbox").mkdir()
            for frame_id in (1, 2):
                image = np.full((32, 32), 120, dtype=np.uint8)
                image[14:19, 14:19] = 30
                Image.fromarray(image).save(data / "image" / f"{frame_id}.png")
                (data / "bbox" / f"{frame_id}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            # Test ID 3 deliberately has no image file: training may not read it.
            split = directory / "split.json"
            split.write_text(json.dumps({"train_ids": [1], "validation_ids": [2], "test_ids": [3]}))
            trained = train_model(data, split, directory / "checkpoint", epochs=1,
                                  steps_per_epoch=1, batch_size=1, patch_size=32,
                                  validation_images=1, channels=(4, 8, 16))
            self.assertEqual(trained["metadata"]["training_ids"], [1])
            self.assertEqual(trained["metadata"]["test_ids_used"], [])
            self.assertTrue(Path(trained["checkpoint_path"]).exists())
            result = run_analysis(data / "image" / "2.png", directory / "analysis", 0.2,
                                  checkpoint_path=trained["checkpoint_path"])
            self.assertTrue(result["trained"])
            self.assertEqual(result["shape"], [32, 32])
            self.assertIsNone(result["metrics"])


if __name__ == "__main__":
    unittest.main()
