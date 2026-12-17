"""Offline tests: no real provider requests or API charges."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .schemas import validate_arguments
from .service import configuration_status, respond


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""})
        self.env.start()
        self.context = {"dataset_id": 2, "frame_id": 7, "experiment_id": 11}

    def tearDown(self):
        self.env.stop()

    def test_local_comparison_submits_real_tools_and_discloses_mode(self):
        seen = []
        def execute(name, args):
            seen.append((name, args))
            return {"experiment_id": len(seen), "status": "queued"}
        answer = respond("Compare direct and reconstruction at 10% and 20%", context=self.context, tool_executor=execute)
        self.assertEqual(answer["mode"], "local")
        self.assertEqual(len(seen), 4)
        self.assertEqual([args["fraction"] for _, args in seen], [.1, .1, .2, .2])
        self.assertIn("no external language model", answer["message"])
        self.assertIn("Queued jobs have no result yet", answer["message"])

    def test_missing_selection_does_not_dispatch(self):
        executor = Mock()
        answer = respond("Analyze at 20%", context={}, tool_executor=executor)
        executor.assert_not_called()
        self.assertIn("Select a dataset", answer["message"])

    def test_invalid_budget_does_not_dispatch(self):
        executor = Mock()
        answer = respond("Analyze at 110%", context=self.context, tool_executor=executor)
        executor.assert_not_called()
        self.assertIn("no greater than 100%", answer["message"])

    def test_question_does_not_accidentally_run_detector(self):
        executor = Mock()
        respond("How does the detector work?", context=self.context, tool_executor=executor)
        executor.assert_not_called()

    def test_sampling_explanation_does_not_start_an_experiment(self):
        executor = Mock()
        respond("What does 20% sampling mean?", context=self.context, tool_executor=executor)
        executor.assert_not_called()

    def test_local_export_uses_selected_experiment(self):
        executor = Mock(return_value={"report_url": "/reports/11/"})
        answer = respond("Export report", context=self.context, tool_executor=executor)
        executor.assert_called_once_with("export_report", {"experiment_id": 11})
        self.assertEqual(answer["sources"][0]["url"], "/reports/11/")

    def test_bounded_dispatch(self):
        executor = Mock(return_value={"status": "queued"})
        answer = respond("Compare 5%, 10%, 20%, 40%, 60%, 80%", context=self.context, tool_executor=executor)
        self.assertEqual(executor.call_count, 5)
        self.assertIn("first five", answer["message"])

    def test_schema_rejects_extra_fields_and_bad_ids(self):
        with self.assertRaises(ValueError):
            validate_arguments("export_report", {"experiment_id": 1, "shell": "anything"})
        with self.assertRaises(ValueError):
            validate_arguments("export_report", {"experiment_id": True})
        with self.assertRaises(ValueError):
            validate_arguments("run_analysis", {"dataset_id": 1, "frame_id": 1, "method": "full", "fraction": .1, "seed": 0})

    @patch("openai.OpenAI")
    def test_openai_responses_tool_roundtrip_and_private_context(self, cls):
        call = SimpleNamespace(type="function_call", name="export_report", arguments=json.dumps({"experiment_id": 11}), call_id="call1")
        client = cls.return_value
        client.responses.create.side_effect = [
            SimpleNamespace(status="completed", output_text="", output=[call], usage=None),
            SimpleNamespace(status="completed", output_text="Report exported for experiment 11.", output=[], usage=SimpleNamespace(input_tokens=8, output_tokens=4)),
        ]
        executor = Mock(return_value={"report_url": "/reports/11/"})
        context = {**self.context, "api_key": "must-not-leak", "annotations": [[1, 2]], "reference_image": "hidden"}
        answer = respond("Export report", context=context, tool_executor=executor, provider="openai", api_key="test-key")
        self.assertEqual(answer["mode"], "openai")
        self.assertEqual(answer["usage"]["output_tokens"], 4)
        self.assertEqual(executor.call_count, 1)
        instructions = client.responses.create.call_args_list[0].kwargs["input"][0]["content"]
        self.assertNotIn("must-not-leak", instructions)
        self.assertNotIn('"reference_image"', instructions)

    @patch("anthropic.Anthropic")
    def test_claude_messages_tool_roundtrip(self, cls):
        client = cls.return_value
        client.messages.create.side_effect = [
            SimpleNamespace(content=[{"type": "tool_use", "id": "tool1", "name": "compare_runs", "input": {"experiment_ids": [11, 12]}}], stop_reason="tool_use", usage=None),
            SimpleNamespace(content=[{"type": "text", "text": "Both experiments are still queued."}], stop_reason="end_turn", usage=None),
        ]
        executor = Mock(return_value={"status": "pending", "experiment_ids": [11, 12]})
        answer = respond("Compare experiments 11 and 12", context=self.context, tool_executor=executor, provider="claude", api_key="test-key")
        self.assertEqual(answer["mode"], "anthropic")
        executor.assert_called_once_with("compare_runs", {"experiment_ids": [11, 12]})

    @patch("openai.OpenAI")
    def test_provider_failure_after_action_does_not_repeat_action(self, cls):
        call = SimpleNamespace(type="function_call", name="export_report", arguments='{"experiment_id":11}', call_id="call1")
        cls.return_value.responses.create.side_effect = [SimpleNamespace(output_text="", output=[call], usage=None, status="completed"), RuntimeError("provider unavailable")]
        executor = Mock(return_value={"report_url": "/reports/11/"})
        answer = respond("Export report", context=self.context, tool_executor=executor, provider="openai", api_key="test-key")
        self.assertEqual(executor.call_count, 1)
        self.assertIn("No actions were repeated", answer["message"])

    @patch("openai.OpenAI")
    def test_provider_failure_before_action_uses_disclosed_local_fallback(self, cls):
        cls.return_value.responses.create.side_effect = RuntimeError("never expose this provider detail")
        executor = Mock(return_value={"report_url": "/reports/11/"})
        answer = respond("Export report", context=self.context, tool_executor=executor, provider="openai", api_key="test-key")
        self.assertEqual(executor.call_count, 1)
        self.assertEqual(answer["mode"], "local")
        self.assertNotIn("never expose", str(answer))

    def test_status_never_exposes_key(self):
        status = configuration_status(api_key="sk-ant-example", provider="auto")
        self.assertTrue(status["anthropic_configured"])
        self.assertFalse(status["openai_configured"])
        self.assertNotIn("sk-ant-example", str(status))


if __name__ == "__main__":
    unittest.main()
