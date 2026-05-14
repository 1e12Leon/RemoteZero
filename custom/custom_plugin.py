import os
import re
import ast
import base64
import requests
import tempfile
import uuid
from io import BytesIO
from PIL import Image
from typing import List, Dict, Any, Optional
from swift.rewards import ORM, orms
import shutil

try:
    from custom.remotezero_trace import (
        RemoteZeroTraceProcessor,
        TraceSampler,
        TraceWriter,
        create_verify_prompt,
        crop_image,
        extract_bboxes,
        extract_image_path,
        extract_query,
        parse_env_bool,
        parse_reward_from_response,
        rows_from_batched_kwargs,
    )
except ModuleNotFoundError:
    from remotezero_trace import (
        RemoteZeroTraceProcessor,
        TraceSampler,
        TraceWriter,
        create_verify_prompt,
        crop_image,
        extract_bboxes,
        extract_image_path,
        extract_query,
        parse_env_bool,
        parse_reward_from_response,
        rows_from_batched_kwargs,
    )

# ==================== 配置区域 ====================
# 验证服务地址（假设运行在GPU 0）
VERIFIER_URL = "http://127.0.0.1:8000/verify"

# ==================== 自验证奖励函数 ====================

class SelfVerifyReward(ORM):
    """
    自验证奖励函数 - 实现"生成-裁剪-自验证"闭环
    无需Ground Truth，通过模型自验证计算奖励
    """

    def __init__(self, args=None, verifier_url: str = VERIFIER_URL, timeout: int = 120,
                 temp_dir: str = "/tmp/self_verify_images", area_penalty_weight: float = 0.5,
                 area_penalty_threshold: float = 0.2, trace_enabled: Optional[bool] = None,
                 trace_dir: Optional[str] = None, **kwargs):
        """
        初始化自验证奖励函数

        Args:
            args: swift框架传入的训练参数配置
            verifier_url: 验证服务地址
            timeout: 请求超时时间（秒）
            temp_dir: 临时图像存储目录
            trace_enabled: 是否记录训练过程trace；None时读取REMOTEZERO_TRACE_ENABLE
            trace_dir: trace输出目录；None时读取REMOTEZERO_TRACE_DIR
            **kwargs: 吸收框架传入的其他未知参数
        """
        super().__init__()
        self.args = args # 如果你需要读取训练参数，可以通过 self.args 访问
        self.verifier_url = verifier_url
        self.timeout = timeout
        self.temp_dir = temp_dir
        self.area_penalty_weight = area_penalty_weight
        self.area_penalty_threshold = area_penalty_threshold


        # 获取进程ID和GPU信息，用于唯一标识
        self.process_id = os.getpid()

        # 获取GPU信息（如果有）
        try:
            import torch
            self.gpu_id = torch.cuda.current_device() if torch.cuda.is_available() else -1
        except:
            self.gpu_id = -1

        # 创建临时目录
        self._create_temp_dir()

        # 创建HTTP会话
        self.session = requests.Session()
        self.session.timeout = timeout

        # Trace 默认关闭；显式设置 trace_enabled 或 REMOTEZERO_TRACE_ENABLE=1 才记录。
        self.trace_sampler = TraceSampler.from_env()
        if trace_enabled is None:
            trace_enabled = parse_env_bool(os.getenv("REMOTEZERO_TRACE_ENABLE"), False)
        elif isinstance(trace_enabled, str):
            trace_enabled = parse_env_bool(trace_enabled, False)
        self.trace_enabled = bool(trace_enabled)
        if self.trace_enabled and "REMOTEZERO_TRACE_SAMPLE_RATE" not in os.environ:
            self.trace_sampler.sample_rate = 1.0
        trace_dir = (trace_dir or os.getenv("REMOTEZERO_TRACE_DIR", "")).strip()
        if self.trace_enabled and not trace_dir:
            output_dir = getattr(args, "output_dir", None) if args is not None else None
            trace_dir = os.path.join(output_dir or "outputs", "remotezero_trace")
        self.trace_writer = TraceWriter(trace_dir) if self.trace_enabled and trace_dir else None
        self.trace_processor = RemoteZeroTraceProcessor(
            verifier_url=self.verifier_url,
            timeout=self.timeout,
            temp_dir=self.process_temp_dir,
            area_penalty_weight=self.area_penalty_weight,
            area_penalty_threshold=self.area_penalty_threshold,
            trace_writer=self.trace_writer,
            session=self.session,
        )

        print(f"✅ 初始化SelfVerifyReward")
        print(f"   验证服务: {verifier_url}")
        print(f"   超时时间: {timeout}s")
        print(f"   临时目录: {temp_dir}")
        print(f"   进程ID: {self.process_id}, GPU ID: {self.gpu_id}")
        print(f"   Trace开关: {'开启' if self.trace_enabled else '关闭'}")
        if self.trace_writer:
            print(f"   Trace目录: {trace_dir}")
            print(f"   Trace采样率: {self.trace_sampler.sample_rate}")
            print(f"   Trace最大记录数: {self.trace_sampler.max_records or 'unlimited'}")

    def _create_temp_dir(self):
        """创建临时目录"""
        # 为当前进程创建子目录
        self.process_temp_dir = os.path.join(
            self.temp_dir, 
            f"pid_{self.process_id}_gpu_{self.gpu_id}"
        )

        # 清理旧目录（如果有）
        if os.path.exists(self.process_temp_dir):
            try:
                shutil.rmtree(self.process_temp_dir)
            except:
                pass

        # 创建新目录
        os.makedirs(self.process_temp_dir, exist_ok=True)
        print(f"   创建临时目录: {self.process_temp_dir}")

    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        """
        计算自验证奖励

        Args:
            completions: 模型生成的输出文本列表（包含<think>和<answer>）
            solution: 真实标注（不使用，仅为了兼容接口）

        Returns:
            list[float]: 奖励值列表 (0.0 到 1.0)
        """
        reward_kwargs = dict(kwargs)
        if solution is not None:
            reward_kwargs["solution"] = solution
        rows = rows_from_batched_kwargs(reward_kwargs, len(completions))
        rewards = []

        for i, completion in enumerate(completions):
            try:
                row = rows[i] if i < len(rows) else {}
                if isinstance(row.get("batch_data"), dict):
                    batch_row = dict(row["batch_data"])
                    batch_row.update({k: v for k, v in row.items() if k != "batch_data"})
                    row = batch_row

                image_path = extract_image_path(row)
                user_query = extract_query(row)
                if not image_path or not user_query:
                    print(f"⚠️ 样本{i}缺少图像或查询，image_path={image_path}, query_len={len(user_query)}")
                    rewards.append(0.0)
                    continue

                trainer_state = reward_kwargs.get("trainer_state")
                global_step = getattr(trainer_state, "global_step", "na")
                sample_id = f"pid{self.process_id}_gpu{self.gpu_id}_step{global_step}_sample{i}"
                write_trace = self.trace_writer is not None and self.trace_sampler.should_record()
                final_reward, trace_record = self.trace_processor.process_sample(
                    completion=completion,
                    image_path=image_path,
                    query=user_query,
                    sample_id=sample_id,
                    write_trace=write_trace,
                )
                if trace_record.get("error"):
                    print(f"⚠️ 样本{i} trace/reward提示: {trace_record['error']}")
                rewards.append(final_reward)

            except Exception as e:
                print(f"❌ 样本{i}奖励计算异常: {e}")
                import traceback
                traceback.print_exc()
                rewards.append(0.0)

        # 如果长度不匹配，补充中性奖励
        if len(rewards) < len(completions):
            print(f"⚠️ 奖励数量({len(rewards)})少于补全数量({len(completions)})，补充中性奖励")
            rewards.extend([0.0] * (len(completions) - len(rewards)))

        return rewards

    def _extract_bbox(self, completion: str) -> List[List[int]]:
        """
        从模型输出中提取bbox坐标

        Args:
            completion: 模型生成的完整文本

        Returns:
            bbox列表，每个bbox为[x1, y1, x2, y2]
        """
        try:
            return extract_bboxes(completion)
        except Exception as e:
            print(f"❌ bbox提取失败: {e}")
            return []

    # def _crop_image(self, image_path: str, bbox_list: List[List[int]]) -> List[Image.Image]:
    #     """
    #     根据bbox列表裁剪图片

    #     Args:
    #         image_path: 原始图片路径
    #         bbox_list: bbox坐标列表

    #     Returns:
    #         裁剪后的图片列表
    #     """
    #     try:
    #         # 打开图片
    #         img = Image.open(image_path).convert("RGB")
    #         w, h = img.size

    #         cropped_images = []
    #         for bbox in bbox_list:
    #             if len(bbox) != 4:
    #                 continue

    #             # 确保坐标有效
    #             x1, y1, x2, y2 = bbox
    #             x1 = max(0, int(min(x1, x2)))
    #             y1 = max(0, int(min(y1, y2)))
    #             x2 = min(w, int(max(x1, x2)))
    #             y2 = min(h, int(max(y1, y2)))

    #             # 确保bbox有合理大小
    #             bbox_area = (x2 - x1) * (y2 - y1)
    #             min_area = 100  # 最小面积阈值
    #             max_area_ratio = 0.9  # 最大面积比例

    #             if (x2 > x1 + 5 and y2 > y1 + 5 and 
    #                 bbox_area >= min_area and 
    #                 bbox_area <= w * h * max_area_ratio):
    #                 cropped = img.crop((x1, y1, x2, y2))
    #                 cropped_images.append(cropped)
    #             else:
    #                 print(f"   ⚠️ 忽略无效bbox: {bbox}, 面积: {bbox_area}, 图像尺寸: {w}x{h}")

    #         return cropped_images

    #     except Exception as e:
    #         print(f"❌ 图片裁剪失败: {e}")
    #         return []

    def _crop_image(self, image_path: str, bbox_list: List[List[int]]) -> List[Any]:
        """
        根据bbox列表裁剪图片 (支持 0-1000 相对坐标转换 + 10% 外扩)

        Args:
            image_path: 原始图片路径
            bbox_list: bbox坐标列表 (假设是 0-1000 的归一化坐标)

        Returns:
            裁剪后的 (图片, 原bbox像素坐标) 列表
        """
        try:
            _, items = crop_image(image_path, bbox_list)
            return [(item["image"], item["pixel_bbox"]) for item in items]
        except Exception as e:
            print(f"❌ 图片裁剪失败: {e}")
            return []

    def _save_temp_image(self, image: Image.Image, sample_idx: int, bbox_idx: int) -> str:
        """
        将图像保存到临时文件并返回文件路径

        Args:
            image: PIL图片对象
            sample_idx: 样本索引
            bbox_idx: bbox索引

        Returns:
            临时文件路径
        """
        try:
            # 生成唯一文件名
            timestamp = str(uuid.uuid4())[:8]
            filename = f"sample_{sample_idx}_bbox_{bbox_idx}_{timestamp}.jpg"
            filepath = os.path.join(self.process_temp_dir, filename)

            # 保存图像
            image.save(filepath, format="JPEG", quality=90)
            # print(f"   保存临时图像: {filepath}")

            return filepath

        except Exception as e:
            print(f"❌ 保存临时图像失败: {e}")
            return ""

    def _create_verify_prompt(self, user_query: str) -> str:
        """
        创建验证用的prompt

        Args:
            user_query: 用户原始查询

        Returns:
            验证prompt文本
        """
        return create_verify_prompt(user_query)

    def _verify_single_bbox(self, cropped_img: Image.Image, 
                           user_query: str, 
                           bbox: List[int],
                           sample_idx: int = 0,
                           bbox_idx: int = 0) -> float:
        """
        验证单个bbox

        Args:
            cropped_img: 裁剪后的图片
            user_query: 用户原始查询
            bbox: bbox坐标
            sample_idx: 样本索引
            bbox_idx: bbox索引

        Returns:
            奖励分数 (0.0 到 1.0)
        """
        result = self.trace_processor.verifier.verify(cropped_img, user_query, sample_idx, bbox_idx)
        if result.error:
            print(f"❌ {result.error}")
        return result.verify_score

    def _parse_reward_from_response(self, verification_text: str, 
                                  api_reward: float) -> float:
        """
        从验证响应中解析奖励分数

        Args:
            verification_text: 验证模型的输出文本
            api_reward: API返回的奖励分数

        Returns:
            解析后的奖励分数
        """
        return parse_reward_from_response(verification_text, api_reward)


class Qwen3Format(ORM):

    def __call__(self, completions, **kwargs) -> List[float]:
        """Reward function that checks if the completion has a specific format."""
        pattern = r'^<(?:thinking|think)>.*?</(?:thinking|think)>\s*<answer>.*?</answer>(?![\s\S])'
        matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completions]
        return [1.0 if match else 0.0 for match in matches]

# 注册奖励函数
orms['self_verify_reward'] = SelfVerifyReward
orms['external_self_verify'] = SelfVerifyReward
orms['qwen3_format'] = Qwen3Format
