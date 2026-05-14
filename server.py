import os
import re
import torch
import uvicorn
import uuid
import math
import asyncio  # 【新增1】引入异步库
import gc       # 【新增2】引入垃圾回收
from typing import List, Dict, Optional, Any, Union
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

# 引入ms-swift的核心组件
from swift import (
    TransformersEngine, 
    RequestConfig, 
    InferRequest
)
from swift.utils import get_logger

# 设置日志
logger = get_logger()

# ----------------------------------------------------------------------
# 1. 数据模型定义 (Pydantic Models)
# ----------------------------------------------------------------------
class VerifyRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    messages: List[Dict] = Field(..., description="对话历史")
    image_path: str = Field(..., description="图像文件路径")
    completion: str = Field(default="", description="占位符，实际不使用")
    temperature: float = 0.0
    max_tokens: int = 2048
    logprobs: bool = True
    top_logprobs: int = 20

class VerifyResponse(BaseModel):
    request_id: str
    reward: float
    verification_reasoning: str
    finish_reason: str

# ----------------------------------------------------------------------
# 2. RemoteReasoner 封装类
# ----------------------------------------------------------------------
class RemoteReasonerWrapper:
    def __init__(self, model_dir: str, adapters: List[str], device_map="auto"):
        self.logger = logger
        self.logger.info(f"正在加载验证模型: {model_dir}")
        engine_kwargs = {
            'model': model_dir,
            'model_type': 'qwen3_vl',
        }
        if adapters:
            engine_kwargs['adapters'] = adapters
        if device_map is not None:
            engine_kwargs['device_map'] = device_map
        try:
            self.engine = TransformersEngine(**engine_kwargs)
        except TypeError:
            # 兼容不同版本 ms-swift 的构造参数名
            fallback_kwargs = {
                'model_id_or_path': model_dir,
                'model_type': 'qwen3_vl',
            }
            if adapters:
                fallback_kwargs['adapters'] = adapters
            if device_map is not None:
                fallback_kwargs['device_map'] = device_map
            self.engine = TransformersEngine(**fallback_kwargs)
        self.logger.info("验证模型加载完成。")

    def predict(self, request: VerifyRequest) -> VerifyResponse:
        """
        执行推理验证
        """
        try:
            # 1. 检查图像
            if not os.path.exists(request.image_path):
                # 容错处理：如果不返回数据，客户端会崩
                self.logger.error(f"图像文件不存在: {request.image_path}")
                return {
                    "request_id": request.request_id,
                    "reward": 0.0,
                    "verification_reasoning": "Image Error",
                    "finish_reason": "error"
                }

            # 2. 准备输入
            input_data = {
                "messages": request.messages,
                "images": [request.image_path]
            }

            # self.logger.info(f"处理请求 {request.request_id}...")

            # 3. 配置生成参数
            req_config = RequestConfig(
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                logprobs=True,
                top_logprobs=5
            )

            # 4. 执行推理
            resp_list = self.engine.infer([input_data], req_config)

            if not resp_list:
                raise ValueError("推理返回空结果")

            resp = resp_list[0]
            choice = resp.choices[0]
            generated_text = choice.message.content
            logprobs_data = choice.logprobs

            # 5. 计算 Soft Reward
            soft_reward = self._calculate_soft_reward(generated_text, logprobs_data)

            self.logger.info(f"Req: {request.request_id[-6:]} | Reward: {soft_reward:.6f} | Ans: {generated_text[-20:]}")

            # 6. 清理和响应
            try:
                if os.path.exists(request.image_path):
                    os.remove(request.image_path)
            except:
                pass

            return {
                "request_id": request.request_id,
                "reward": soft_reward,
                "verification_reasoning": generated_text,
                "finish_reason": "stop"
            }

        except Exception as e:
            self.logger.error(f"推理错误: {str(e)}")
            return {
                "request_id": request.request_id,
                "reward": 0.0,
                "verification_reasoning": f"Error: {str(e)}",
                "finish_reason": "error"
            }
        finally:
            # 【关键】稍微清理一下显存，保证长时间运行稳定
            # if torch.cuda.is_available():
            #     torch.cuda.empty_cache()
            pass

    def _calculate_soft_reward(self, text: str, logprobs_data: Any) -> float:
        """
        Soft Reward 计算 (保持你的倒序扫描逻辑不变)
        """
        token_list = []
        try:
            if isinstance(logprobs_data, list):
                token_list = logprobs_data
            elif isinstance(logprobs_data, dict):
                token_list = logprobs_data.get('content') or logprobs_data.get('tokens')
                if not token_list:
                    token_list = list(logprobs_data.values())
            elif hasattr(logprobs_data, 'content'):
                token_list = logprobs_data.content
        except Exception as e:
            self.logger.error(f"Structure parsing failed: {e}")

        if not token_list:
            return 1.0 if "yes" in text[-50:].lower() else 0.0

        reversed_tokens = token_list[::-1]
        target_token_prob = 0.0
        found_decision = False

        # logger.info(f"Starting Reverse Scan...") 

        for i, item in enumerate(reversed_tokens):
            token_str = ""
            logprob = -100.0
            top_logprobs = []

            if isinstance(item, dict):
                token_str = item.get('token', '').lower().strip()
                logprob = item.get('logprob', -100.0)
                top_logprobs = item.get('top_logprobs', [])
            else:
                token_str = getattr(item, 'token', '').lower().strip()
                logprob = getattr(item, 'logprob', -100.0)
                top_logprobs = getattr(item, 'top_logprobs', [])

            if token_str in ['<', '>', '/', 'answer', 'ans', 'wer', '', ' ']:
                continue
            if 'answer' in token_str: 
                continue

            if 'yes' in token_str:
                target_token_prob = math.exp(logprob)
                found_decision = True
                break 
            elif 'no' in token_str:
                found_decision = True
                if top_logprobs:
                    for top_item in top_logprobs:
                        if isinstance(top_item, dict):
                            t_str = top_item.get('token', '').lower().strip()
                            t_lp = top_item.get('logprob', -100.0)
                        else:
                            t_str = getattr(top_item, 'token', '').lower().strip()
                            t_lp = getattr(top_item, 'logprob', -100.0)

                        if 'yes' in t_str:
                            target_token_prob = math.exp(t_lp)
                            break
                if target_token_prob == 0.0:
                    target_token_prob = 0.0001
                break

            if i > 50:
                break

        if not found_decision:
            if "yes" in text[-50:].lower():
                return 1.0
            return 0.0

        return max(0.0, min(1.0, target_token_prob))

# ----------------------------------------------------------------------
# 3. FastAPI App
# ----------------------------------------------------------------------
reasoner: Optional[RemoteReasonerWrapper] = None

# 【改动1】全局异步锁：这把锁是解决你"连接失败"的核心
# 它会让所有并发请求排队，而不是把服务器冲垮
inference_lock = asyncio.Lock()

# /file_system/goosefsx/whu/users/ruijie.luo/intern/yaoliang/Data/Models/Qwen3-VL-8B-Instruct
# /disk/deepdata/dataset/RemoteReason/RemoteReason_VG_7B/v12-20250804-091245/checkpoint-1790-merged
# /file_system/goosefsx/whu/users/ruijie.luo/intern/yaoliang/Workspace/RemoteZero_Checkpoints/Qwen3-VL/v6-20260205-100434/checkpoint-75-merged
# /disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen2.5-VL-7B-test/EarthReason/v3-20260109-161944/checkpoint-180-merged/
@asynccontextmanager
async def lifespan(app: FastAPI):
    global reasoner
    model_path = os.getenv("MODEL_PATH", "/disk/deepdata/workspace/yl_workspace/RemoteZero/Qwen3-VL-8B-self_dapo/v4-20260314-170542/checkpoint-220-merged")
    adapters = []
    reasoner = RemoteReasonerWrapper(model_dir=model_path, adapters=adapters)
    yield
    if reasoner:
        del reasoner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

app = FastAPI(lifespan=lifespan)

@app.post("/verify", response_model=VerifyResponse)
async def verify_endpoint(request: VerifyRequest):
    if reasoner is None:
        raise HTTPException(status_code=503, detail="Model initializing")

    # 【改动2】加锁 + 线程池执行
    # 1. async with inference_lock: 强制排队，永远不会有2个请求同时进GPU
    # 2. await asyncio.to_thread: 把推理放到后台线程，FastAPI主线程继续呼吸，
    #    这样客户端就不会因为超时或握手失败而报错了。
    async with inference_lock:
        return await asyncio.to_thread(reasoner.predict, request)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)