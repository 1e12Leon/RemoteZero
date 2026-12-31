"""Frozen crop verifier for RemoteZero (equation 6). Run with MODEL_PATH=... python server.py."""

import base64
import math
import os
import threading
from contextlib import asynccontextmanager
from io import BytesIO

from PIL import Image

from custom.remotezero_trace import create_verify_prompt

MAX_PIXELS = 802_816


def decode_crop(encoded: str) -> Image.Image:
    """Only accept inline crops. The verifier never opens a caller-supplied path."""
    data = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
        return image.convert("RGB")


class Verifier:
    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_path)
        ids = self.processor.tokenizer.encode("Yes", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("The verifier must encode 'Yes' as one token.")
        self.yes_id = ids[0]
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto"
        )
        self.model.requires_grad_(False)
        self.model.eval()

    def predict(self, image: Image.Image, query: str) -> dict:
        import torch

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": create_verify_prompt(query)},
            ],
        }]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            images_kwargs={
                "min_pixels": self.processor.image_processor.size["shortest_edge"],
                "max_pixels": MAX_PIXELS,
            },
        ).to(self.model.device)
        inputs.pop("token_type_ids", None)
        # The prompt asks for an immediate Yes/No. Keep the complete vocabulary
        # at the first answer position, including tokens other than Yes and No.
        with torch.inference_mode():
            outputs = self.model(**inputs, use_cache=False, logits_to_keep=1, return_dict=True)
            logits = outputs.logits[0, -1].float()
            score = logits.softmax(dim=-1)[self.yes_id].item()
            if not math.isfinite(score):
                raise RuntimeError("Verifier returned a non-finite probability.")
            decision = self.processor.tokenizer.decode([logits.argmax().item()])
        return {"reward": score, "verification_reasoning": decision, "finish_reason": "stop"}


def create_app():
    from fastapi import Body, FastAPI, HTTPException

    model_path = os.environ.get("MODEL_PATH", "")
    if not model_path.strip():
        raise ValueError("Set MODEL_PATH to a verifier model ID or merged checkpoint directory.")

    @asynccontextmanager
    async def lifespan(app):
        app.state.verifier = Verifier(model_path)
        try:
            yield
        finally:
            del app.state.verifier

    app = FastAPI(lifespan=lifespan)
    inference_lock = threading.Lock()

    @app.get("/health")
    async def health():
        return {"model_path": model_path, "ready": True}

    @app.post("/verify")
    def verify(image_base64: str = Body(..., min_length=1), query: str = Body(..., min_length=1)):
        query = query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="Missing query.")
        # FastAPI dispatches this synchronous handler to a worker thread.
        # Serialize access to the frozen model while keeping /health responsive.
        with inference_lock:
            try:
                image = decode_crop(image_base64)
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                raise HTTPException(status_code=422, detail="Expected a base64 PNG or JPEG crop.") from exc
            # A failed forward pass must be an HTTP error, never a training reward.
            return app.state.verifier.predict(image, query)

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("REMOTEZERO_PORT", "8000")))
