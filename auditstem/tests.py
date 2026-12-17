"""Django integration checks for real scientific jobs and information boundaries.

Fixtures are deliberately tiny and generated locally. These tests never call a
paid language-model API and never read or alter the application's user database.
"""

import csv
import hashlib
import io
import json
import uuid
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings

from . import services, views
from .models import ChatMessage, Checkpoint, Dataset, Experiment, Frame, Job, Run
from .worker import process_job


class ProductIntegrationTests(TestCase):
    def setUp(self):
        self.fixture_parent = Path(settings.VAR_DIR).resolve() / "test-fixtures"
        self.fixture_root = self.fixture_parent / uuid.uuid4().hex
        self.fixture_root.mkdir(parents=True, exist_ok=False)
        self.settings_override = override_settings(VAR_DIR=self.fixture_root, JOB_MODE="native", OPEN_ACCESS=False)
        self.settings_override.enable()
        self.addCleanup(self.settings_override.disable)
        self.addCleanup(self._clean_owned_fixture)
        views.RUNTIME_SETTINGS.clear()
        self.addCleanup(views.RUNTIME_SETTINGS.clear)
        users = get_user_model()
        self.owner = users.objects.create_user("researcher", password="A-long-test-password-125")
        self.other = users.objects.create_user("another-lab", password="Another-test-password-125")
        self.client.force_login(self.owner)
        self.other_client = Client()
        self.other_client.force_login(self.other)
        y, x = np.mgrid[:96, :96]
        image = np.full((96, 96), 40.0)
        for cy in range(8, 96, 12):
            for cx in range(8, 96, 12):
                image += 140 * np.exp(-((x-cx)**2 + (y-cy)**2) / 5)
        image -= 25 * np.exp(-((x-48)**2 + (y-48)**2) / 12)
        self.image_path = self.fixture_root / "field.png"
        Image.fromarray(np.uint8(np.clip(image, 0, 255))).save(self.image_path)
        self.label_path = self.fixture_root / "field.txt"
        self.label_path.write_text("0 0.5 0.5 0.05 0.05\n", encoding="utf-8")
        self.dataset = Dataset.objects.create(owner=self.owner, name="Tiny STEM fixture")
        self.frame = Frame.objects.create(
            dataset=self.dataset, name="96-pixel test field", image_path=str(self.image_path),
            width=96, height=96, sha256=hashlib.sha256(self.image_path.read_bytes()).hexdigest(),
            split="validation",
        )

    def _clean_owned_fixture(self):
        # Delete only this test's explicitly generated UUID directory.
        root = self.fixture_root.resolve()
        assert root.parent == self.fixture_parent.resolve()
        assert len(root.name) == 32
        if root.exists():
            for entry in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                if entry.is_file():
                    entry.unlink()
                elif entry.is_dir():
                    entry.rmdir()
            root.rmdir()

    def post_json(self, url, payload, client=None):
        return (client or self.client).post(url, json.dumps(payload), content_type="application/json")

    def create_experiment(self, **changes):
        payload = {"dataset_id": self.dataset.pk, "image_id": self.frame.pk,
                   "fractions": [.2], "methods": ["direct"], "seed": 125}
        payload.update(changes)
        response = self.post_json("/api/experiments/", payload)
        self.assertEqual(response.status_code, 201, response.content)
        return Experiment.objects.get(pk=response.json()["id"])

    def finish(self, experiment):
        job = experiment.jobs.get()
        # TestCase owns an outer DB transaction. The worker normally manages its
        # own standalone connection, so suppress only that lifecycle operation.
        with patch("auditstem.worker.close_old_connections"):
            result = process_job(job.pk)
        job.refresh_from_db()
        experiment.refresh_from_db()
        self.assertEqual(job.status, "succeeded", result)
        self.assertEqual(experiment.status, "succeeded", result)
        return job

    def label_frame(self):
        self.frame.annotation_path = str(self.label_path)
        self.frame.annotation_count = 1
        self.frame.save(update_fields=["annotation_path", "annotation_count"])

    def test_anonymous_api_access_is_rejected(self):
        anonymous = Client()
        for url in ("/api/datasets/", "/api/experiments/", "/api/jobs/", "/api/settings/", "/api/chat/"):
            with self.subTest(url=url):
                self.assertIn(anonymous.get(url).status_code, (401, 403))
        self.assertEqual(anonymous.get("/datasets/").status_code, 302)

    def test_open_access_uses_the_demo_account_on_this_computer_only(self):
        with override_settings(OPEN_ACCESS=True):
            visitor = Client(enforce_csrf_checks=True)
            self.assertEqual(visitor.get("/datasets/").status_code, 200)
            self.assertEqual(visitor.get("/datasets/", REMOTE_ADDR="192.0.2.10").status_code, 302)
            self.assertEqual(self.post_json("/api/settings/", {"provider": "local"}, visitor).status_code, 403)

    def test_owner_boundaries_cover_data_jobs_pages_and_artifacts(self):
        experiment = self.create_experiment()
        run = experiment.runs.get()
        artifact = self.fixture_root / "observed.png"
        artifact.write_bytes(self.image_path.read_bytes())
        run.result = {"artifacts": {"observed": str(artifact)}}
        run.save(update_fields=["result"])
        urls = (
            f"/api/datasets/{self.dataset.pk}/", f"/datasets/{self.dataset.pk}/",
            f"/api/frames/{self.frame.pk}/preview/", f"/api/experiments/{experiment.pk}/",
            f"/experiments/{experiment.pk}/", f"/api/jobs/{experiment.jobs.get().pk}/",
            f"/api/runs/{run.pk}/artifacts/observed/",
            f"/api/experiments/{experiment.pk}/report/", f"/api/experiments/{experiment.pk}/export/",
        )
        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(self.other_client.get(url).status_code, 404)
        self.assertEqual(self.other_client.get("/api/datasets/").json(), [])
        response = self.post_json("/api/experiments/", {"dataset_id": self.dataset.pk, "image_id": self.frame.pk}, self.other_client)
        self.assertEqual(response.status_code, 400)

    def test_artifact_endpoint_rejects_paths_outside_artifact_store(self):
        experiment = self.create_experiment()
        run = experiment.runs.get()
        run.result = {"artifacts": {"observed": str(Path(settings.BASE_DIR) / "AuditSTEM-methodology.md")}}
        run.save(update_fields=["result"])
        self.assertEqual(self.client.get(f"/api/runs/{run.pk}/artifacts/observed/").status_code, 404)

    def test_invalid_sampling_budgets_do_not_create_jobs(self):
        for fractions in ([0], [.001], [1.1], [-.2], [.1, .2, .3, .4, .5, .6, .7]):
            with self.subTest(fractions=fractions):
                response = self.post_json("/api/experiments/", {
                    "dataset_id": self.dataset.pk, "image_id": self.frame.pk, "fractions": fractions,
                })
                self.assertEqual(response.status_code, 400)
        self.assertEqual(Job.objects.count(), 0)
        self.assertEqual(Experiment.objects.count(), 0)

    def test_image_upload_pairs_annotations_and_rejects_invalid_files(self):
        response = self.client.post("/api/datasets/", {
            "name": "Uploaded labelled field",
            "images": [SimpleUploadedFile("field.png", self.image_path.read_bytes(), content_type="image/png")],
            "annotations": [SimpleUploadedFile("field.txt", self.label_path.read_bytes(), content_type="text/plain")],
        })
        self.assertEqual(response.status_code, 201, response.content)
        uploaded = Dataset.objects.get(pk=response.json()["id"])
        frame = uploaded.images.get()
        self.assertEqual(uploaded.owner, self.owner)
        self.assertEqual((frame.width, frame.height), (96, 96))
        self.assertEqual(frame.annotation_count, 1)
        self.assertTrue(Path(frame.image_path).is_file())
        self.assertTrue(Path(frame.annotation_path).is_file())
        self.assertNotIn("image_path", response.json()["images"][0])
        count = Dataset.objects.count()
        bad_image = self.client.post("/api/datasets/", {
            "images": [SimpleUploadedFile("broken.png", b"not a PNG", content_type="image/png")],
        })
        self.assertEqual(bad_image.status_code, 400)
        bad_annotation = self.client.post("/api/datasets/", {
            "images": [SimpleUploadedFile("field.png", self.image_path.read_bytes(), content_type="image/png")],
            "annotations": [SimpleUploadedFile("field.txt", b"0 1.4 0.5 0.1 0.1\n", content_type="text/plain")],
        })
        self.assertEqual(bad_annotation.status_code, 400)
        self.assertEqual(Dataset.objects.count(), count)

    def test_real_unlabelled_analysis_has_no_accuracy_metrics(self):
        experiment = self.create_experiment(fractions=[.1, .2], methods=["direct", "reconstruction"])
        self.finish(experiment)
        data = self.client.get(f"/api/experiments/{experiment.pk}/").json()
        self.assertEqual(data["mode"], "analysis")
        self.assertEqual(data["evaluation_scope"], "unlabelled")
        self.assertEqual(len(data["runs"]), 4)
        for run in data["runs"]:
            self.assertEqual(run["status"], "succeeded")
            self.assertIsNone(run["metrics"])
            self.assertIn("baseline", run["model_name"].lower())
            self.assertEqual(run["measured_pixels"], round(run["fraction"] * 96 * 96))
            self.assertGreater(run["latency_ms"], 0)
            response = self.client.get(run["artifacts"]["observed_url"])
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response["Content-Type"], "image/png")
            response.close()

    def test_benchmark_metrics_and_reference_are_locked_until_all_runs_finish(self):
        self.label_frame()
        experiment = self.create_experiment(fractions=[.1, .2])
        experiment.status = "running"
        experiment.save(update_fields=["status"])
        first = experiment.runs.first()
        first.status = "succeeded"
        first.result = {"metrics": {"precision": 1.0, "recall": 1.0}, "detections": []}
        first.save(update_fields=["status", "result"])
        partial = self.client.get(f"/api/experiments/{experiment.pk}/").json()
        self.assertTrue(all(run["metrics"] is None for run in partial["runs"]))
        for suffix in ("reference", "report", "export"):
            self.assertEqual(self.client.get(f"/api/experiments/{experiment.pk}/{suffix}/").status_code, 403)
        self.finish(experiment)
        complete = self.client.get(f"/api/experiments/{experiment.pk}/").json()
        for run in complete["runs"]:
            metrics = run["metrics"]
            self.assertEqual(metrics["annotation_count"], 1)
            self.assertEqual(metrics["area_denominator"], "original_full_field_of_view")
            self.assertAlmostEqual(metrics["false_positives_per_megapixel"], metrics["false_positives"] / (96 * 96 / 1_000_000))
        reference = self.client.get(f"/api/experiments/{experiment.pk}/reference/")
        self.assertEqual(reference.status_code, 200)
        reference.close()

    def test_final_test_requires_explicit_lock_and_disallows_reuse_after_reveal(self):
        self.label_frame()
        self.frame.split = "test"
        self.frame.save(update_fields=["split"])
        payload = {"dataset_id": self.dataset.pk, "image_id": self.frame.pk, "fractions": [.2]}
        self.assertEqual(self.post_json("/api/experiments/", payload).status_code, 400)
        experiment = self.create_experiment(final_test=True)
        self.finish(experiment)
        response = self.client.get(f"/api/experiments/{experiment.pk}/reference/")
        self.assertEqual(response.status_code, 200)
        response.close()
        payload["final_test"] = True
        self.assertEqual(self.post_json("/api/experiments/", payload).status_code, 400)

    def test_completed_report_and_zip_contain_real_coordinates_and_configuration(self):
        self.label_frame()
        experiment = self.create_experiment(name="Experiment <script>alert(1)</script>")
        self.finish(experiment)
        response = self.client.get(f"/api/experiments/{experiment.pk}/report/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "&lt;script&gt;")
        self.assertNotContains(response, "<script>alert(1)</script>")
        bundle = self.client.get(f"/api/experiments/{experiment.pk}/export/")
        self.assertEqual(bundle.status_code, 200)
        self.assertEqual(bundle["Content-Type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
            self.assertEqual(len(archive.namelist()), len(set(archive.namelist())))
            data = json.loads(archive.read("experiment.json"))
            self.assertEqual(data["id"], experiment.pk)
            self.assertEqual(data["config"]["frame_sha256"], self.frame.sha256)
            self.assertIn("report.html", archive.namelist())
            run = experiment.runs.get()
            rows = list(csv.reader(io.StringIO(archive.read(f"run-{run.pk}/detections.csv").decode())))
            self.assertEqual(rows[0], ["x", "y", "score"])
            self.assertEqual(len(rows) - 1, run.result["count"])
            self.assertIn(f"run-{run.pk}/result.json", archive.namelist())
            enriched_result = json.loads(archive.read(f"run-{run.pk}/result.json"))
            self.assertEqual(enriched_result["provenance"]["frame_sha256"], self.frame.sha256)
            self.assertIn(f"run-{run.pk}/artifacts/result.json", archive.namelist())

    def test_queued_cancellation_stops_before_scientific_execution(self):
        experiment = self.create_experiment()
        job = experiment.jobs.get()
        response = self.post_json(f"/api/jobs/{job.pk}/cancel/", {})
        self.assertEqual(response.status_code, 200)
        with patch("auditstem.worker.close_old_connections"), patch("auditstem.worker.process_analysis") as analysis:
            result = process_job(job.pk)
        analysis.assert_not_called()
        self.assertEqual(result["status"], "cancelled")
        job.refresh_from_db()
        experiment.refresh_from_db()
        self.assertEqual(job.status, "cancelled")
        self.assertEqual(experiment.status, "cancelled")
        self.assertTrue(all(run.status == "cancelled" for run in experiment.runs.all()))

    def test_provider_settings_do_not_return_or_share_credentials(self):
        key = "sk-test-not-a-real-provider-key-125"
        result = self.post_json("/api/settings/", {"provider": "local", "api_key": key}).json()
        self.assertTrue(result["key_configured"])
        self.assertNotIn(key, json.dumps(result))
        readback = self.client.get("/api/settings/").json()
        self.assertNotIn(key, json.dumps(readback))
        self.assertFalse(self.other_client.get("/api/settings/").json()["key_configured"])
        cleared = self.post_json("/api/settings/", {"provider": "local", "clear_key": True}).json()
        self.assertFalse(cleared["key_configured"])

    def test_local_chat_executes_real_queued_analysis_and_records_history(self):
        self.post_json("/api/settings/", {"provider": "local"})
        response = self.post_json("/api/chat/", {
            "message": "Analyze this frame at 20% sampling",
            "context": {"dataset_id": self.dataset.pk, "frame_id": self.frame.pk},
        })
        self.assertEqual(response.status_code, 200, response.content)
        data = response.json()
        self.assertEqual(data["mode"], "local")
        self.assertIn("no external language model", data["message"])
        self.assertEqual(data["tool_calls"][0]["name"], "run_analysis")
        experiment = Experiment.objects.get()
        self.assertEqual(experiment.owner, self.owner)
        self.assertEqual(experiment.frame, self.frame)
        self.assertEqual(experiment.runs.get().fraction, .2)
        self.assertEqual(experiment.jobs.get().status, "queued")
        self.assertEqual(ChatMessage.objects.filter(owner=self.owner).count(), 2)
        self.assertEqual(self.other_client.get("/api/chat/").json(), [])

    def test_chat_rejects_another_owners_context(self):
        response = self.post_json("/api/chat/", {
            "message": "Analyze at 20%", "context": {"dataset_id": self.dataset.pk, "frame_id": self.frame.pk},
        }, self.other_client)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(Job.objects.count(), 0)

    def test_session_authenticated_api_still_requires_csrf_token(self):
        browser = Client(enforce_csrf_checks=True)
        browser.force_login(self.owner)
        response = self.post_json("/api/settings/", {"provider": "local"}, browser)
        self.assertEqual(response.status_code, 403)

    def test_checkpoints_are_owner_scoped_with_explicit_shared_models(self):
        private = Checkpoint.objects.create(owner=self.owner, name="Private checkpoint", path="unused.pt")
        shared = Checkpoint.objects.create(owner=None, name="Shared checkpoint", path="unused-shared.pt")
        own = self.client.get("/api/checkpoints/").json()
        other = self.other_client.get("/api/checkpoints/").json()
        self.assertEqual({item["id"] for item in own}, {private.pk, shared.pk})
        self.assertEqual({item["id"] for item in other}, {shared.pk})
