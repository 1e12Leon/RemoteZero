"""CPU-only tests for box and mask evaluation."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from scripts.evaluate import box_iou, evaluate, main


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def run_cli(self, dataset, *args):
        stream = StringIO()
        with redirect_stdout(stream):
            main(["--dataset", str(dataset), *args])
        return json.loads(stream.getvalue())

    def test_continuous_box_iou(self):
        target = [0, 0, 100, 100]
        self.assertAlmostEqual(box_iou(target, [50, 50, 150, 150]), 1 / 7)
        self.assertEqual(box_iou(target, [100, 0, 150, 100]), 0)
        self.assertEqual(box_iou(target, [0, 0, 50.5, 100]), 0.505)

    @patch("scripts.evaluate.PolicyInferencer")
    def test_completions_include_invalid_predictions_and_threshold(self, policy):
        dataset = self.root / "data.json"
        output = self.root / "details" / "scores.jsonl"
        rows = [
            {"bbox": [0, 0, 100, 100], "completion": answer}
            for answer in (
                "<think>x</think><answer>[[0,0,100,100]]</answer>",
                "[0,0,50,100]",
                "[100,100,200,200]",
                "[]",
                "[[0,0,100,100],[100,100,200,200]]",
                "invalid",
                "[0,0,1010,100]",
            )
        ]
        rows.append({"bbox": [0, 0, 100, 100]})
        dataset.write_text(json.dumps(rows))
        summary = self.run_cli(dataset, "--from-completions", "--output", str(output))
        self.assertEqual(summary, {"count": 8, "invalid": 5, "Acc@0.5": 25, "Pr@0.5": 25, "mIoU": 18.75})
        records = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([record["iou"] for record in records], [1, 0.5, 0, 0, 0, 0, 0, 0])
        self.assertFalse(records[2]["error"])  # Valid prediction with no overlap.
        self.assertTrue(all(record["error"] for record in records[3:]))
        self.assertEqual(self.run_cli(output, "--from-completions"), summary)
        policy.assert_not_called()

    @patch("scripts.evaluate.PolicyInferencer")
    def test_model_only_receives_image_and_query(self, policy):
        dataset = self.root / "data.jsonl"
        row = {
            "images": ["source.png"],
            "messages": [
                {"role": "user", "content": "<image>Find the park"},
                {"role": "assistant", "content": "[0,0,100,100]"},
            ],
            "bbox": [0, 0, 100, 100],
            "completion": "[0,0,100,100]",
        }
        dataset.write_text(json.dumps(row) + "\n")
        policy.return_value.infer.return_value = "[0,0,40,100]"
        summary = self.run_cli(dataset, "--model", "merged")
        policy.assert_called_once_with("merged", "qwen3_vl", 512, 0.0)
        policy.return_value.infer.assert_called_once_with(str(self.root / "source.png"), "Find the park")
        self.assertEqual(summary["mIoU"], 40)
        self.assertEqual(summary["Acc@0.5"], 0)

    def test_mask_mode_uses_nonzero_foreground_without_resizing(self):
        Image.new("L", (2, 1), 1).save(self.root / "gt.png")
        prediction = Image.new("L", (2, 1))
        prediction.putpixel((0, 0), 255)
        prediction.save(self.root / "half.png")
        Image.new("L", (1, 1), 255).save(self.root / "wrong-size.png")
        dataset = self.root / "masks.jsonl"
        dataset.write_text("".join(
            json.dumps({"mask": "gt.png", "predicted_mask": path}) + "\n"
            for path in ("half.png", "wrong-size.png", "missing.png", "gt.png")
        ))
        summary = self.run_cli(dataset, "--mask-mode")
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["invalid"], 2)
        self.assertEqual(summary["Pr@0.5"], 50)
        self.assertEqual(summary["mIoU"], 37.5)

    def test_invalid_targets_and_empty_dataset(self):
        with self.assertRaises(ValueError):
            evaluate([])
        summary, results = evaluate([{"bbox": [0, 0, 0, 0], "completion": "[0,0,1000,1000]"}])
        self.assertEqual(summary["invalid"], 1)
        self.assertEqual(results[0]["iou"], 0)

    @unittest.skipUnless(
        all(find_spec(name) for name in ("torch", "torchvision", "transformers")),
        "Install PyTorch, torchvision and Transformers for the SAM2 processor test.",
    )
    def test_sam2_from_completions_without_box_labels(self):
        import torch
        from transformers import Sam2ImageProcessorFast, Sam2Model, Sam2Processor

        Image.new("RGB", (12, 4)).save(self.root / "source.png")
        target = Image.new("L", (12, 4))
        target.paste(255, (0, 0, 6, 4))
        target.save(self.root / "truth.png")
        dataset = self.root / "data.json"
        dataset.write_text(json.dumps([
            {"images": ["source.png"], "mask": "truth.png", "completion": answer}
            for answer in ("[250,125,750,875]", "[]")
        ]))
        processor = Sam2Processor(Sam2ImageProcessorFast(size={"height": 32, "width": 32}))
        model = Mock(device="cpu")
        model.eval.return_value = model.requires_grad_.return_value = model
        model.return_value.pred_masks = torch.tensor([[[[[1., -1.], [1., -1.]]]]])
        with patch.object(Sam2Processor, "from_pretrained", return_value=processor), \
                patch.object(Sam2Model, "from_pretrained", return_value=model):
            summary = self.run_cli(dataset, "--from-completions", "--sam2", "offline")
        model.eval.assert_called_once()
        model.requires_grad_.assert_called_once_with(False)
        model.assert_called_once()
        inputs = model.call_args.kwargs
        self.assertEqual(set(inputs), {"pixel_values", "input_boxes", "multimask_output"})
        self.assertFalse(inputs["multimask_output"])
        # Original pixel box [3, 0.5, 9, 3.5], then processor resize to 32 x 32.
        self.assertEqual(inputs["input_boxes"].tolist(), [[[8, 4, 24, 28]]])
        self.assertEqual(summary["invalid"], 1)
        self.assertEqual(summary["mIoU"], 50)

    def test_model_errors_abort_instead_of_counting_as_misses(self):
        row = {"images": ["source.png"], "query": "Find a park", "mask": "truth.png"}
        policy, segmenter = Mock(), Mock()
        policy.infer.return_value = "[0,0,50,50]"
        segmenter.predict.side_effect = ValueError("SAM2 failed")
        with self.assertRaisesRegex(ValueError, "SAM2 failed"):
            evaluate([row], inferencer=policy, segmenter=segmenter)
        segmenter.predict.assert_called_once_with("source.png", [0, 0, 50, 50])
        policy.infer.side_effect = OSError("policy failed")
        with self.assertRaisesRegex(OSError, "policy failed"):
            evaluate([row], inferencer=policy, segmenter=segmenter)


if __name__ == "__main__":
    unittest.main()
