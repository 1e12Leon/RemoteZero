import asyncio
import math
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from swift import RequestConfig, TransformersEngine
from swift.utils import get_logger


logger = get_logger()


class VerifyBatchItem(BaseModel):
    item_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    messages: List[Dict]
    image_path: str
    delete_after: bool = True


class VerifyBatchRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    items: List[VerifyBatchItem]
    temperature: float = 0.0
    max_tokens: int = 2048
    logprobs: bool = True
    top_logprobs: int = 5


class VerifyBatchResult(BaseModel):
    item_id: str
    yes_prob: float
    yes_logprob: float
    verification_reasoning: str
    finish_reason: str
    error: str = ""


class VerifyBatchResponse(BaseModel):
    request_id: str
    results: List[VerifyBatchResult]


class CompositeReasonerWrapper:
    def __init__(self, model_dir: str, adapters: List[str], device_map: str = "auto") -> None:
        logger.info(f"正在加载composite验证模型: {model_dir}")
        engine_kwargs = {
            "model": model_dir,
            "model_type": os.getenv("MODEL_TYPE", "qwen3_vl"),
        }
        if adapters:
            engine_kwargs["adapters"] = adapters
        if device_map is not None:
            engine_kwargs["device_map"] = device_map
        try:
            self.engine = TransformersEngine(**engine_kwargs)
        except TypeError:
            fallback_kwargs = {
                "model_id_or_path": model_dir,
                "model_type": engine_kwargs["model_type"],
            }
            if adapters:
                fallback_kwargs["adapters"] = adapters
            if device_map is not None:
                fallback_kwargs["device_map"] = device_map
            self.engine = TransformersEngine(**fallback_kwargs)
        logger.info("composite验证模型加载完成。")

    def predict_batch(self, request: VerifyBatchRequest) -> Dict[str, Any]:
        results = []
        for item in request.items:
            results.append(self._predict_one(item, request))
        return {"request_id": request.request_id, "results": results}

    def _predict_one(self, item: VerifyBatchItem, request: VerifyBatchRequest) -> Dict[str, Any]:
        try:
            if not os.path.exists(item.image_path):
                return {
                    "item_id": item.item_id,
                    "yes_prob": 0.0,
                    "yes_logprob": math.log(1e-6),
                    "verification_reasoning": "Image Error",
                    "finish_reason": "error",
                    "error": f"Image not found: {item.image_path}",
                }
            input_data = {
                "messages": item.messages,
                "images": [item.image_path],
            }
            req_config = RequestConfig(
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                logprobs=request.logprobs,
                top_logprobs=request.top_logprobs,
            )
            resp_list = self.engine.infer([input_data], req_config)
            if not resp_list:
                raise ValueError("推理返回空结果")
            choice = resp_list[0].choices[0]
            generated_text = choice.message.content
            yes_prob, yes_logprob = self._extract_yes_probability(generated_text, choice.logprobs)
            logger.info(f"Item: {item.item_id} | p_yes: {yes_prob:.6f} | Ans: {generated_text[-20:]}")
            return {
                "item_id": item.item_id,
                "yes_prob": yes_prob,
                "yes_logprob": yes_logprob,
                "verification_reasoning": generated_text,
                "finish_reason": choice.finish_reason or "stop",
                "error": "",
            }
        except Exception as exc:
            logger.error(f"composite验证错误: {exc}")
            return {
                "item_id": item.item_id,
                "yes_prob": 0.0,
                "yes_logprob": math.log(1e-6),
                "verification_reasoning": f"Error: {exc}",
                "finish_reason": "error",
                "error": str(exc),
            }
        finally:
            if item.delete_after:
                try:
                    if os.path.exists(item.image_path):
                        os.remove(item.image_path)
                except OSError:
                    pass

    def _extract_yes_probability(self, text: str, logprobs_data: Any) -> tuple:
        token_list = self._normalize_logprob_items(logprobs_data)
        if not token_list:
            prob = 1.0 if "yes" in text[-50:].lower() else 0.0
            return prob, math.log(max(prob, 1e-6))

        for idx, item in enumerate(reversed(token_list)):
            token_str, logprob, top_logprobs = self._read_logprob_item(item)
            token_str = token_str.lower().strip()
            if token_str in {"<", ">", "/", "answer", "ans", "wer", "", " "}:
                continue
            if "answer" in token_str:
                continue
            if "yes" in token_str:
                prob = math.exp(logprob)
                return max(0.0, min(1.0, prob)), logprob
            if "no" in token_str:
                for top_item in top_logprobs or []:
                    top_token, top_logprob, _ = self._read_logprob_item(top_item)
                    if "yes" in top_token.lower().strip():
                        prob = math.exp(top_logprob)
                        return max(0.0, min(1.0, prob)), top_logprob
                return 1e-6, math.log(1e-6)
            if idx > 50:
                break

        prob = 1.0 if "yes" in text[-50:].lower() else 0.0
        return prob, math.log(max(prob, 1e-6))

    @staticmethod
    def _normalize_logprob_items(logprobs_data: Any) -> List[Any]:
        try:
            if isinstance(logprobs_data, list):
                return logprobs_data
            if isinstance(logprobs_data, dict):
                token_list = logprobs_data.get("content") or logprobs_data.get("tokens")
                return token_list or list(logprobs_data.values())
            if hasattr(logprobs_data, "content"):
                return logprobs_data.content
        except Exception as exc:
            logger.error(f"logprob结构解析失败: {exc}")
        return []

    @staticmethod
    def _read_logprob_item(item: Any) -> tuple:
        if isinstance(item, dict):
            return item.get("token", ""), item.get("logprob", -100.0), item.get("top_logprobs", [])
        return getattr(item, "token", ""), getattr(item, "logprob", -100.0), getattr(item, "top_logprobs", [])


reasoner: Optional[CompositeReasonerWrapper] = None
inference_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global reasoner
    model_path = os.getenv(
        "MODEL_PATH",
        "/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen3-VL-8B-self_dapo/v4-20260314-170542/checkpoint-220-merged",
    )
    adapters = []
    reasoner = CompositeReasonerWrapper(model_dir=model_path, adapters=adapters)
    yield
    if reasoner:
        del reasoner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


app = FastAPI(lifespan=lifespan)


@app.post("/verify_batch", response_model=VerifyBatchResponse)
async def verify_batch_endpoint(request: VerifyBatchRequest):
    if reasoner is None:
        raise HTTPException(status_code=503, detail="Model initializing")
    async with inference_lock:
        return await asyncio.to_thread(reasoner.predict_batch, request)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
