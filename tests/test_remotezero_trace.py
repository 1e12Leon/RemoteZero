"""CPU-only checks of the single-region objective with controlled verifier replies."""

import base64
import json
import os
import runpy
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
from PIL import Image

from custom.remotezero_trace import (
    RemoteZeroTraceProcessor,
    TraceWriter,
    bbox_1000_to_pixel,
    create_verify_prompt,
    extract_bboxes,
)


class RewardTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = str(self.root / "source.png")
        Image.new("RGB", (200, 100), "white").save(self.path)
        self.session = Mock(spec=requests.Session)
        self.response = self.session.post.return_value
        self.response.json.return_value = {"reward": 0.8, "verification_reasoning": "Yes"}

    def score(self, completion, **kwargs):
        processor = RemoteZeroTraceProcessor(session=self.session, **kwargs)
        return processor.process_sample(completion, self.path, "Find the field", "sample", write_trace=True)

    def test_parser_uses_answer_only(self):
        self.assertEqual(extract_bboxes("[0,0,1000,1000]"), [[0, 0, 1000, 1000]])
        response = "<thinking>[1,2,3,4]</thinking>\n<answer>[[10,20,30.5,40]]</answer>"
        self.assertEqual(extract_bboxes(response), [[10, 20, 30.5, 40]])
        self.assertEqual(extract_bboxes("<think>[1,2,3,4]</think>"), [])
        self.assertEqual(extract_bboxes("<think><answer>[1,2,3,4]</answer>"), [])

    def test_invalid_or_multiple_boxes_get_floor_without_verification(self):
        for answer in (
            "[]", "", "bad", "[1,2,3,4,5]", "[true,2,3,4]", "[-1,0,1,2]",
            "[1,2,3,1001]", "[2,2,2,3]", "[2,3,1,4]", "[1,2,3,NaN]",
            "[[1,2,3,4],[10,20,30,40]]", "[1,2,3,4]</answer><answer>[5,6,7,8]",
        ):
            with self.subTest(answer=answer):
                reward, record = self.score(f"<think>[1,2,3,4]</think><answer>{answer}</answer>")
                self.assertAlmostEqual(reward, -0.4)
                self.assertTrue(record["error"])
        self.session.post.assert_not_called()

    def test_padding_changes_verifier_input_only(self):
        reward, record = self.score("[250,250,750,750]", trace_writer=TraceWriter(self.root / "trace"))
        self.assertAlmostEqual(reward, 0.775)
        self.assertEqual(record["area_ratio"], [0.25])
        self.assertEqual(record["pred_pixel_bboxes"], [[50, 25, 150, 75]])
        self.assertEqual(record["pixel_bboxes"], [[35, 17, 165, 83]])
        self.assertTrue(Path(record["overlay_path"]).exists())
        self.assertTrue(Path(record["crop_paths"][0]).exists())
        payload = self.session.post.call_args.kwargs["json"]
        self.assertEqual(set(payload), {"image_base64", "query"})
        self.assertEqual(payload["query"], "Find the field")
        with Image.open(BytesIO(base64.b64decode(payload["image_base64"]))) as crop:
            self.assertEqual(crop.size, (130, 66))
            self.assertEqual(crop.format, "PNG")
        strict, _ = self.score("[250,250,750,750]", crop_expand_ratio=0)
        self.assertEqual(strict, reward)

    def test_crop_is_clipped_to_image(self):
        self.assertEqual(bbox_1000_to_pixel([0, 100, 300, 1000], 100, 200), [0, 0, 35, 200])

    def test_extreme_aspect_ratio_cannot_reach_qwen(self):
        Image.new("RGB", (1000, 1000), "white").save(self.path)
        reward, record = self.score("[0,0,1,1000]")
        self.assertAlmostEqual(reward, -0.4)
        self.assertIn("Qwen", record["error"])
        self.session.post.assert_not_called()

    def test_data_errors_abort(self):
        processor = RemoteZeroTraceProcessor(session=self.session)
        with self.assertRaises(ValueError):
            processor.process_sample("[0,0,100,100]", self.path, "", "sample")
        with self.assertRaises(FileNotFoundError):
            processor.process_sample("[0,0,100,100]", str(self.root / "absent.png"), "Find a car", "sample")
        self.session.post.assert_not_called()

    def test_zero_score_is_authoritative_and_negative_rewards_survive(self):
        self.response.json.return_value = {"reward": 0.0, "verification_reasoning": "Yes"}
        reward, _ = self.score("[0,0,1000,1000]")
        self.assertEqual(reward, -0.4)
        self.assertEqual(self.score("[0,0,100,100]")[0], 0.0)

    def test_env_overrides(self):
        os.environ.update(
            REMOTEZERO_VERIFIER_URL="http://example.invalid/verify",
            REMOTEZERO_CROP_EXPAND_RATIO="0.1",
            REMOTEZERO_AREA_WEIGHT="0.25",
            REMOTEZERO_AREA_THRESHOLD="0.05",
        )
        reward, record = self.score("[250,250,750,750]")
        self.assertEqual(self.session.post.call_args.args[0], os.environ["REMOTEZERO_VERIFIER_URL"])
        self.assertAlmostEqual(reward, 0.75)
        self.assertEqual(record["pixel_bboxes"], [[40, 20, 160, 80]])
        self.assertAlmostEqual(self.score("[]")[0], -0.2375)

    def test_invalid_parameters(self):
        for kwargs in (
            {"area_penalty_weight": -1}, {"area_penalty_threshold": 1.1},
            {"area_penalty_threshold": float("nan")}, {"crop_expand_ratio": -0.1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RemoteZeroTraceProcessor(**kwargs)

    def test_transport_errors_abort_and_write_diagnostic_trace(self):
        writer = TraceWriter(self.root / "trace")
        for exc in (requests.ConnectionError("offline"), requests.Timeout("timed out")):
            self.session.post.side_effect = exc
            with self.assertRaisesRegex(RuntimeError, "Verifier failure"):
                self.score("[100,100,500,500]", trace_writer=writer)
        records = [json.loads(line) for line in writer.trace_path.read_text().splitlines()]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["error"], "offline")
        self.assertIsNone(records[0]["final_reward"])
        self.assertTrue(records[0]["crop_paths"])

    def test_verifier_malformed_or_error_response_is_never_a_label(self):
        for score in (None, -1, True, "0.5", float("nan"), 1.01):
            self.response.json.return_value = {"reward": score, "verification_reasoning": "Yes"}
            with self.subTest(score=score), self.assertRaises(RuntimeError):
                self.score("[100,100,500,500]")
        self.response.json.return_value = {"reward": 0, "finish_reason": "error", "verification_reasoning": "No"}
        with self.assertRaises(RuntimeError):
            self.score("[100,100,500,500]")
        self.response.raise_for_status.side_effect = requests.HTTPError("503")
        with self.assertRaisesRegex(RuntimeError, "503"):
            self.score("[100,100,500,500]")

    def test_ms_swift_batch_input_is_label_free(self):
        # Match the ms-swift external-file loader and ORM registration without importing torch.
        class ORM:
            def __init__(self, args=None):
                self.args = args

        registry = SimpleNamespace(ORM=ORM, orms={})
        plugin = Path(__file__).resolve().parents[1] / "custom" / "custom_plugin.py"
        with patch.dict(sys.modules, {"swift.rewards": registry}), patch.object(
            sys, "path", [str(plugin.parent), *sys.path]
        ):
            runpy.run_path(str(plugin))
        self.assertEqual(list(registry.orms), ["self_verify_reward"])
        reward_fn = registry.orms["self_verify_reward"](args=SimpleNamespace(output_dir=str(self.root)))
        reward_fn.trace_processor.verifier.session = self.session
        batch = {
            "images": [[{"bytes": None, "path": self.path}], [self.path]],
            "messages": [
                [{"role": "user", "content": "<image> Find the field"}, {"role": "assistant", "content": "other"}],
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Locate a car"}]}],
            ],
        }
        completions = ["[250,250,750,750]", "<think>x</think><answer>[0,0,100,100]</answer>"]
        scores = reward_fn(completions, **batch)
        self.assertEqual(scores, [0.775, 0.8])
        self.assertEqual(scores, reward_fn(completions, solution=["incorrect", "ignored"], **batch))
        queries = [call.kwargs["json"]["query"] for call in self.session.post.call_args_list]
        self.assertEqual(queries, ["Find the field", "Locate a car"] * 2)
        self.assertNotIn("<think>", create_verify_prompt(queries[0]))
        with self.assertRaises(ValueError):
            reward_fn(completions, query=["mismatched"])
        self.session.post.side_effect = requests.Timeout()
        with self.assertRaises(RuntimeError):
            reward_fn(completions, **batch)


if __name__ == "__main__":
    unittest.main()
