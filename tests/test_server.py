"""CPU checks for the frozen verifier. No trained weights or network required."""

import base64
import os
import unittest
from importlib.util import find_spec
from io import BytesIO
from unittest.mock import MagicMock, patch

from PIL import Image

import server


def encoded_crop(fmt="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (32, 64), "white").save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class VerifierTest(unittest.TestCase):
    def test_inline_crops_only(self):
        for fmt in ("PNG", "JPEG"):
            image = server.decode_crop(encoded_crop(fmt))
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (32, 64))
        with self.assertRaises(ValueError):
            server.decode_crop("/tmp/image.png")
        with self.assertRaises(OSError):
            server.decode_crop(base64.b64encode(b"bad image").decode("ascii"))

    def test_model_frozen_and_multitoken_yes_rejected(self):
        transformers = MagicMock()
        processor = transformers.AutoProcessor.from_pretrained.return_value
        loader = transformers.AutoModelForImageTextToText.from_pretrained
        with patch.dict("sys.modules", {"transformers": transformers, "torch": MagicMock()}):
            processor.tokenizer.encode.return_value = [3, 5]
            with self.assertRaisesRegex(ValueError, "one token"):
                server.Verifier("invalid")
            loader.assert_not_called()
            processor.tokenizer.encode.return_value = [3]
            verifier = server.Verifier("merged-round-0")
        self.assertEqual(verifier.yes_id, 3)
        processor.tokenizer.encode.assert_called_with("Yes", add_special_tokens=False)
        verifier.model.requires_grad_.assert_called_once_with(False)
        verifier.model.eval.assert_called_once_with()

    @unittest.skipUnless(find_spec("torch"), "Install PyTorch for the CPU logit test.")
    def test_first_token_full_softmax(self):
        import torch

        verifier = server.Verifier.__new__(server.Verifier)
        verifier.model = MagicMock()
        verifier.model.device = "cpu"
        verifier.processor = MagicMock()
        verifier.processor.tokenizer.decode.return_value = "No"
        verifier.processor.image_processor.size = {"shortest_edge": 3136}
        apply = verifier.processor.apply_chat_template
        apply.return_value.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
        verifier.yes_id = 0

        # Yes is outside the top five. Other tokens contribute to normalization.
        logits = torch.tensor([[[99.0, 0, 0, 0, 0, 0], [0.0, 6, 5, 4, 3, 2]]])
        verifier.model.return_value.logits = logits
        image = Image.new("RGB", (64, 64))
        result = verifier.predict(image, "Find the field")
        self.assertAlmostEqual(result["reward"], torch.softmax(logits[0, -1], -1)[0].item())
        self.assertEqual(result["verification_reasoning"], "No")
        self.assertEqual(result["finish_reason"], "stop")
        self.assertIs(apply.call_args.args[0][0]["content"][0]["image"], image)
        self.assertEqual(apply.call_args.kwargs["images_kwargs"]["max_pixels"], 802816)
        self.assertTrue(apply.call_args.kwargs["add_generation_prompt"])
        self.assertEqual(verifier.model.call_args.kwargs["logits_to_keep"], 1)
        logits[0, -1, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            verifier.predict(image, "Find the field")

    @unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"), "Install FastAPI and httpx for HTTP tests.")
    def test_http_contract(self):
        from fastapi.testclient import TestClient

        with patch.dict(os.environ, MODEL_PATH=""):
            with self.assertRaisesRegex(ValueError, "MODEL_PATH"):
                server.create_app()
        with patch.dict(os.environ, MODEL_PATH="/round-0/merged"), patch("server.Verifier") as cls:
            with TestClient(server.create_app(), raise_server_exceptions=False) as client:
                cls.assert_called_once_with("/round-0/merged")
                self.assertEqual(client.get("/health").json(), {"ready": True, "model_path": "/round-0/merged"})
                predict = cls.return_value.predict
                expected = {"reward": 0.87, "verification_reasoning": "Yes", "finish_reason": "stop"}
                predict.return_value = expected
                data = {"image_base64": encoded_crop(), "query": "Locate a field"}
                self.assertEqual(client.post("/verify", json=data).json(), expected)
                self.assertEqual(predict.call_args.args[0].size, (32, 64))
                self.assertEqual(predict.call_args.args[1], data["query"])
                for bad in [dict(data, query=" "), dict(data, image_base64="!"), {"image_path": "/tmp/input"}]:
                    self.assertEqual(client.post("/verify", json=bad).status_code, 422)
                predict.assert_called_once()
                predict.side_effect = RuntimeError("failed forward pass")
                error = client.post("/verify", json=data)
                self.assertEqual(error.status_code, 500)
                self.assertNotIn("reward", error.text)


if __name__ == "__main__":
    unittest.main()
