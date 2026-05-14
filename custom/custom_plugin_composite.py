import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image, ImageDraw

try:
    from swift.rewards import ORM, orms
except Exception:
    from swift.plugin import ORM, orms

try:
    from custom.remotezero_trace import (
        TraceSampler,
        TraceWriter,
        extract_bboxes,
        extract_image_path,
        extract_query,
        rows_from_batched_kwargs,
        utc_timestamp,
    )
except ModuleNotFoundError:
    from remotezero_trace import (
        TraceSampler,
        TraceWriter,
        extract_bboxes,
        extract_image_path,
        extract_query,
        rows_from_batched_kwargs,
        utc_timestamp,
    )


DEFAULT_BATCH_VERIFIER_URL = "http://127.0.0.1:8000/verify_batch"
EPS = 1e-6


def env_value(names: List[str], default: Optional[str] = None) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value is not None:
            return value
    return default


def env_bool_any(names: List[str], default: bool = False) -> bool:
    value = env_value(names)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int_any(names: List[str], default: int) -> int:
    try:
        return int(env_value(names, str(default)))
    except (TypeError, ValueError):
        return default


def env_float_any(names: List[str], default: float) -> float:
    try:
        return float(env_value(names, str(default)))
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_box(box: List[int], width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return [
        max(0, min(width, x1)),
        max(0, min(height, y1)),
        max(0, min(width, x2)),
        max(0, min(height, y2)),
    ]


def normalized_1000_to_pixel(box: List[int], width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = [clamp(float(v), 0.0, 1000.0) for v in box[:4]]
    pixel = [
        int(round(x1 / 1000.0 * width)),
        int(round(y1 / 1000.0 * height)),
        int(round(x2 / 1000.0 * width)),
        int(round(y2 / 1000.0 * height)),
    ]
    return normalize_box(pixel, width, height)


def expand_box(box: List[int], width: int, height: int, ratio: float) -> List[int]:
    x1, y1, x2, y2 = box
    box_w = max(0, x2 - x1)
    box_h = max(0, y2 - y1)
    pad_x = int(round(box_w * ratio))
    pad_y = int(round(box_h * ratio))
    return normalize_box([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], width, height)


def box_area(box: List[int]) -> float:
    return float(max(0, box[2] - box[0]) * max(0, box[3] - box[1]))


def valid_box(box: List[int], min_size: int = 10) -> bool:
    return box[2] - box[0] >= min_size and box[3] - box[1] >= min_size


def create_verify_prompt(user_query: str) -> str:
    return (
        f"User Query: {user_query}\n\n"
        "The provided image is a verifier view. The left side is the original remote sensing image "
        "with one candidate region highlighted in red. The right side is a padded local crop around "
        "the same highlighted region.\n\n"
        "Objective Verification: Decide whether the highlighted region is a reasonable and spatially "
        "precise answer to the User Query. A Yes answer requires all of the following:\n"
        "1. The highlighted region satisfies the user's functional intent, not just a superficial object name.\n"
        "2. The region is spatially reasonable in the full-image context.\n"
        "3. The box is neither too large nor too small, and does not include a large amount of irrelevant area.\n\n"
        "Please analyze objectively and output your answer strictly as:\n"
        "<think>Your reasoning here</think>\n"
        "<answer>Yes</answer> or <answer>No</answer>"
    )


def create_no_box_verify_prompt(user_query: str) -> str:
    return (
        f"User Query: {user_query}\n\n"
        "The model predicted no bounding box. Inspect the full remote sensing image and decide whether "
        "there is any reasonable region in the image that satisfies the user's functional intent.\n\n"
        "Answer Yes if such a region appears to exist. Answer No only if the image does not contain any "
        "reasonable answer to the query.\n\n"
        "Please analyze objectively and output your answer strictly as:\n"
        "<think>Your reasoning here</think>\n"
        "<answer>Yes</answer> or <answer>No</answer>"
    )


def draw_highlight(image: Image.Image, box: List[int]) -> Image.Image:
    highlighted = image.convert("RGBA")
    overlay = Image.new("RGBA", highlighted.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(tuple(box), fill=(255, 0, 0, 48), outline=(255, 0, 0, 255), width=4)
    return Image.alpha_composite(highlighted, overlay).convert("RGB")


def make_composite_view(image: Image.Image, box: List[int], crop_box: List[int]) -> Image.Image:
    left = draw_highlight(image, box)
    crop = image.crop(tuple(crop_box))
    crop_rel_box = [
        box[0] - crop_box[0],
        box[1] - crop_box[1],
        box[2] - crop_box[0],
        box[3] - crop_box[1],
    ]
    right = draw_highlight(crop, normalize_box(crop_rel_box, crop.width, crop.height))
    gap = max(16, min(48, image.width // 32))
    width = left.width + gap + right.width
    height = max(left.height, right.height)
    composite = Image.new("RGB", (width, height), "white")
    composite.paste(left, (0, 0))
    composite.paste(right, (left.width + gap, 0))
    return composite


class BatchVerifierClient:
    def __init__(
        self,
        verifier_url: str = DEFAULT_BATCH_VERIFIER_URL,
        timeout: int = 120,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.verifier_url = verifier_url
        self.timeout = timeout
        self.session = session or requests.Session()

    def verify_batch(self, items: List[Dict[str, Any]], user_query: str) -> List[Dict[str, Any]]:
        if not items:
            return []
        payload_items = []
        for item in items:
            messages = item.get("messages")
            if messages is None:
                messages = [{"role": "user", "content": create_verify_prompt(user_query)}]
            payload_items.append({
                "item_id": item["item_id"],
                "image_path": item["image_path"],
                "messages": messages,
                "delete_after": item.get("delete_after", True),
            })
        response = self.session.post(
            self.verifier_url,
            json={"items": payload_items, "temperature": 0.0, "max_tokens": 2048, "top_logprobs": 5},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Verifier HTTP {response.status_code}: {response.text}")
        data = response.json()
        results = data.get("results", data if isinstance(data, list) else [])
        return results


class CompositeSelfVerifyReward(ORM):
    def __init__(
        self,
        args=None,
        verifier_url: str = DEFAULT_BATCH_VERIFIER_URL,
        timeout: int = 120,
        temp_dir: str = "/tmp/composite_verify_images",
        area_penalty_weight: Optional[float] = None,
        area_penalty_threshold: Optional[float] = None,
        coord_mode: Optional[str] = None,
        crop_expand_ratio: Optional[float] = None,
        min_box_size: Optional[int] = None,
        reward_clip_min: Optional[float] = None,
        reward_clip_max: Optional[float] = None,
        verifier_client: Optional[Any] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.args = args
        self.verifier_url = env_value(["REMOTEZERO_COMPOSITE_VERIFIER_URL"], verifier_url)
        self.timeout = timeout
        self.temp_dir = Path(env_value(["REMOTEZERO_COMPOSITE_TEMP_DIR"], temp_dir))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.area_penalty_weight = area_penalty_weight if area_penalty_weight is not None else env_float_any(
            ["REMOTEZERO_COMPOSITE_AREA_WEIGHT"], 0.5)
        self.area_penalty_threshold = area_penalty_threshold if area_penalty_threshold is not None else env_float_any(
            ["REMOTEZERO_COMPOSITE_AREA_THRESHOLD"], 0.2)
        self.coord_mode = (coord_mode or env_value(
            ["REMOTEZERO_COMPOSITE_COORD_MODE"],
            "normalized_1000",
        )).lower()
        self.crop_expand_ratio = crop_expand_ratio if crop_expand_ratio is not None else env_float_any(
            ["REMOTEZERO_COMPOSITE_CROP_EXPAND_RATIO"], 0.1)
        self.min_box_size = min_box_size if min_box_size is not None else env_int_any(
            ["REMOTEZERO_COMPOSITE_MIN_BOX_SIZE"], 10)
        self.reward_clip_min = reward_clip_min if reward_clip_min is not None else env_float_any(
            ["REMOTEZERO_COMPOSITE_REWARD_CLIP_MIN"], -5.0)
        self.reward_clip_max = reward_clip_max if reward_clip_max is not None else env_float_any(
            ["REMOTEZERO_COMPOSITE_REWARD_CLIP_MAX"], 5.0)
        self.verifier_client = verifier_client or BatchVerifierClient(self.verifier_url, self.timeout)
        self.trace_enabled = env_bool_any(["REMOTEZERO_COMPOSITE_TRACE_ENABLE"], False)
        self.trace_sampler = TraceSampler.from_env()
        if self.trace_enabled and "REMOTEZERO_TRACE_SAMPLE_RATE" not in os.environ:
            self.trace_sampler.sample_rate = 1.0
        trace_dir = (env_value(["REMOTEZERO_COMPOSITE_TRACE_DIR"], "") or "").strip()
        if self.trace_enabled and not trace_dir:
            output_dir = getattr(args, "output_dir", None) if args is not None else None
            trace_dir = os.path.join(output_dir or "outputs", "composite_trace")
        self.trace_writer = TraceWriter(trace_dir) if self.trace_enabled and trace_dir else None
        self.process_id = os.getpid()

        print("✅ 初始化CompositeSelfVerifyReward")
        print(f"   验证服务: {self.verifier_url}")
        print(f"   坐标模式: {self.coord_mode}")
        print("   验证视图: 原图高亮 + padded local crop")
        print(f"   面积惩罚: weight={self.area_penalty_weight}, threshold={self.area_penalty_threshold}")
        print(f"   Trace开关: {'开启' if self.trace_enabled else '关闭'}")

    def __call__(self, completions: List[str], solution: Optional[List[str]] = None, **kwargs) -> List[float]:
        reward_kwargs = dict(kwargs)
        if solution is not None:
            reward_kwargs["solution"] = solution
        rows = rows_from_batched_kwargs(reward_kwargs, len(completions))
        rewards = []
        for idx, completion in enumerate(completions):
            try:
                row = rows[idx] if idx < len(rows) else {}
                image_path = extract_image_path(row)
                query = extract_query(row)
                if not image_path or not query:
                    rewards.append(0.0)
                    continue
                trainer_state = reward_kwargs.get("trainer_state")
                global_step = getattr(trainer_state, "global_step", "na")
                sample_id = f"pid{self.process_id}_step{global_step}_sample{idx}"
                write_trace = self.trace_writer is not None and self.trace_sampler.should_record()
                reward, record = self.score_completion(completion, image_path, query, sample_id, write_trace)
                if record.get("error"):
                    print(f"⚠️ composite reward sample {idx}: {record['error']}")
                rewards.append(reward)
            except Exception as exc:
                print(f"❌ composite reward sample {idx} failed: {exc}")
                rewards.append(0.0)
        if len(rewards) < len(completions):
            rewards.extend([0.0] * (len(completions) - len(rewards)))
        return rewards

    def _to_pixel_box(self, bbox: List[int], width: int, height: int) -> List[int]:
        if self.coord_mode in {"pixel", "pixels", "absolute"}:
            return normalize_box(bbox, width, height)
        return normalized_1000_to_pixel(bbox, width, height)

    def _save_crop(self, image: Image.Image, crop_box: List[int], sample_id: str, item_id: str) -> str:
        path = self.temp_dir / f"{sample_id}_{item_id}_{uuid.uuid4().hex[:8]}.jpg"
        image.crop(tuple(crop_box)).save(path, format="JPEG", quality=90)
        return str(path)

    def _save_image(self, image: Image.Image, sample_id: str, item_id: str) -> str:
        path = self.temp_dir / f"{sample_id}_{item_id}_{uuid.uuid4().hex[:8]}.jpg"
        image.save(path, format="JPEG", quality=90)
        return str(path)

    def _make_verifier_item(self, image: Image.Image, sample_id: str, pos_box: List[int]) -> Dict[str, Any]:
        pos_crop_box = expand_box(pos_box, image.width, image.height, self.crop_expand_ratio)
        composite = make_composite_view(image, pos_box, pos_crop_box)
        return {
            "item_id": "pos",
            "role": "positive",
            "box": pos_box,
            "crop_box": pos_crop_box,
            "image_path": self._save_image(composite, sample_id, "composite"),
            "delete_after": True,
        }

    def _score_box(
        self,
        image: Image.Image,
        query: str,
        sample_id: str,
        pos_box: List[int],
    ) -> Tuple[float, Dict[str, Any]]:
        verifier_item = self._make_verifier_item(image, sample_id, pos_box)
        verifier_items = [verifier_item]
        verify_results = self.verifier_client.verify_batch(verifier_items, query)
        result_by_id = {str(item.get("item_id")): item for item in verify_results}
        pos_result = result_by_id.get("pos", {})
        pos_prob = float(pos_result.get("yes_prob", pos_result.get("reward", 0.0)) or 0.0)
        pos_logprob = float(pos_result.get("yes_logprob", math.log(max(pos_prob, EPS))))

        area_ratio = box_area(pos_box) / float(image.width * image.height + EPS)
        area_penalty = self.area_penalty_weight * max(0.0, area_ratio - self.area_penalty_threshold)
        raw_reward = pos_logprob - area_penalty
        reward = clamp(raw_reward, self.reward_clip_min, self.reward_clip_max)
        return reward, {
            "pos_box": pos_box,
            "pos_prob": pos_prob,
            "pos_logprob": pos_logprob,
            "crop_box": verifier_item["crop_box"],
            "composite_path": verifier_item["image_path"],
            "area_ratio": area_ratio,
            "area_penalty": area_penalty,
            "raw_reward": raw_reward,
            "reward": reward,
            "verifier_items": verifier_items,
            "verify_results": verify_results,
        }

    def score_completion(
        self,
        completion: str,
        image_path: str,
        query: str,
        sample_id: str,
        write_trace: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        record = {
            "sample_id": sample_id,
            "image_path": image_path,
            "query": query,
            "completion": completion,
            "pred_bboxes": [],
            "box_scores": [],
            "final_reward": 0.0,
            "timestamp": utc_timestamp(),
            "error": "",
        }
        if not os.path.exists(image_path):
            record["error"] = f"Image not found: {image_path}"
            return 0.0, record
        image = Image.open(image_path).convert("RGB")
        bboxes = extract_bboxes(completion)
        record["pred_bboxes"] = bboxes
        if not bboxes:
            full_path = self._save_crop(image, [0, 0, image.width, image.height], sample_id, "full")
            try:
                result = self.verifier_client.verify_batch(
                    [{
                        "item_id": "full",
                        "image_path": full_path,
                        "role": "full",
                        "box": [0, 0, image.width, image.height],
                        "messages": [{"role": "user", "content": create_no_box_verify_prompt(query)}],
                    }],
                    query,
                )[0]
                full_prob = float(result.get("yes_prob", result.get("reward", 0.0)) or 0.0)
                reward = 1.0 - full_prob
            except Exception as exc:
                record["error"] = f"empty-box verification failed: {exc}"
                reward = 0.0
            record["final_reward"] = reward
            return reward, record

        scores = []
        for box_idx, bbox in enumerate(bboxes):
            pixel_box = self._to_pixel_box(bbox, image.width, image.height)
            if not valid_box(pixel_box, self.min_box_size):
                continue
            score, detail = self._score_box(image, query, f"{sample_id}_box{box_idx}", pixel_box)
            detail["bbox_index"] = box_idx
            detail["input_bbox"] = bbox
            record["box_scores"].append(detail)
            scores.append(score)
        reward = max(scores) if scores else 0.0
        record["final_reward"] = reward
        if write_trace:
            self._write_trace(record, image)
        return reward, record

    def _write_trace(self, record: Dict[str, Any], image: Image.Image) -> None:
        if not self.trace_writer:
            return
        try:
            sample_id = record["sample_id"]
            record["original_path"] = self.trace_writer.save_original(record["image_path"], sample_id)
            all_boxes = [detail["pos_box"] for detail in record["box_scores"]]
            if all_boxes:
                record["overlay_path"] = self.trace_writer.save_overlay(image, all_boxes, sample_id)
            self.trace_writer.append(record)
        except Exception as exc:
            record["error"] = (record.get("error", "") + f"; trace write failed: {exc}").strip("; ")


class Qwen3Format(ORM):
    def __call__(self, completions, **kwargs) -> List[float]:
        pattern = r'^<(?:thinking|think)>.*?</(?:thinking|think)>\s*<answer>.*?</answer>(?![\s\S])'
        matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completions]
        return [1.0 if match else 0.0 for match in matches]


orms["composite_self_verify_reward"] = CompositeSelfVerifyReward
orms["composite_self_verify"] = CompositeSelfVerifyReward
orms["qwen3_format"] = Qwen3Format
