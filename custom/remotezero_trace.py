import ast
import json
import os
import random
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests
from PIL import Image, ImageDraw


DEFAULT_VERIFIER_URL = "http://127.0.0.1:8000/verify"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_env_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_rank() -> int:
    for key in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        value = os.getenv(key)
        if value is not None:
            try:
                return int(value)
            except ValueError:
                return 0
    return 0


def extract_tag_text(text: str, tags: Iterable[str]) -> str:
    for tag in tags:
        match = re.search(fr"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def split_completion(completion: str) -> Tuple[str, str]:
    think = extract_tag_text(completion, ("think", "thinking"))
    answer = extract_tag_text(completion, ("answer",))
    if not answer:
        answer = completion.strip()
    return think, answer


def extract_bboxes(completion: str) -> List[List[int]]:
    """Extract 0-1000 bbox coordinates from a RemoteZero completion."""
    _, answer_text = split_completion(completion)
    if not answer_text or answer_text.strip() == "[]":
        return []

    try:
        parsed = ast.literal_eval(answer_text)
        if isinstance(parsed, list):
            if not parsed:
                return []
            if isinstance(parsed[0], (int, float)) and len(parsed) >= 4:
                return [[int(float(coord)) for coord in parsed[:4]]]
            if isinstance(parsed[0], list):
                bboxes = []
                for bbox in parsed:
                    if isinstance(bbox, list) and len(bbox) >= 4:
                        try:
                            bboxes.append([int(float(coord)) for coord in bbox[:4]])
                        except (TypeError, ValueError):
                            continue
                return bboxes
    except (SyntaxError, ValueError, TypeError):
        pass

    pattern = r"\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]?"
    bboxes = []
    for match in re.findall(pattern, answer_text):
        try:
            bboxes.append([int(float(coord)) for coord in match])
        except (TypeError, ValueError):
            continue
    return bboxes


def create_verify_prompt(user_query: str) -> str:
    return (
        f"User Query: {user_query}\n\n"
        "Objective Verification: Does the provided image accurately show "
        "the object or scene described in the User Query above?\n\n"
        "Please analyze objectively and output your answer strictly as:\n"
        "<think>Your reasoning here</think>\n"
        "<answer>Yes</answer> or <answer>No</answer>"
    )


def parse_reward_from_response(verification_text: str, api_reward: float) -> float:
    if 0.0 <= api_reward <= 1.0 and api_reward != 0.0:
        return api_reward

    answer_match = re.search(r"<answer>(.*?)</answer>", verification_text, re.DOTALL | re.IGNORECASE)
    if answer_match:
        answer_text = answer_match.group(1).strip().lower()
        if answer_text == "yes":
            return 1.0
        if answer_text == "no":
            return 0.0

    text_lower = verification_text.lower()
    if "yes" in text_lower and "no" not in text_lower:
        return 1.0
    if "no" in text_lower and "yes" not in text_lower:
        return 0.0

    positive_keywords = [
        "yes", "correct", "accurate", "matches", "does show",
        "good", "valid", "true", "right", "positive", "affirmative"
    ]
    negative_keywords = [
        "no", "incorrect", "inaccurate", "does not", "doesn't",
        "not show", "wrong", "invalid", "false", "negative"
    ]
    pos_count = sum(1 for word in positive_keywords if word in text_lower)
    neg_count = sum(1 for word in negative_keywords if word in text_lower)
    if pos_count > neg_count:
        return 0.8
    if neg_count > pos_count:
        return 0.2
    return 0.0


def _image_path_from_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("path", "image_path", "img_path", "image"):
            candidate = value.get(key)
            if isinstance(candidate, str):
                return candidate
        return ""
    if isinstance(value, (list, tuple)) and value:
        return _image_path_from_value(value[0])
    return ""


def extract_image_path(row: Dict[str, Any]) -> str:
    for key in ("raw_image", "image_path", "img_path", "image", "images"):
        path = _image_path_from_value(row.get(key))
        if path:
            return path
    return ""


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(str(item["text"]))
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts).strip()
    return ""


def extract_query(row: Dict[str, Any]) -> str:
    for key in ("query", "prompt", "text", "input", "instruction", "question", "problem"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                content = _message_content_to_text(message.get("content"))
                if content:
                    return content
    return ""


def rows_from_batched_kwargs(kwargs: Dict[str, Any], size: int) -> List[Dict[str, Any]]:
    rows = []
    for index in range(size):
        row = {}
        for key, value in kwargs.items():
            if key == "trainer_state":
                continue
            if isinstance(value, (list, tuple)) and len(value) > index:
                row[key] = value[index]
            else:
                row[key] = value
        rows.append(row)
    return rows


def bbox_1000_to_pixel(
    bbox: List[int],
    img_w: int,
    img_h: int,
    expand_ratio: float = 0.1,
) -> List[int]:
    n_x1, n_y1, n_x2, n_y2 = bbox[:4]
    n_x1 = max(0, min(1000, n_x1))
    n_y1 = max(0, min(1000, n_y1))
    n_x2 = max(0, min(1000, n_x2))
    n_y2 = max(0, min(1000, n_y2))

    real_x1 = (n_x1 / 1000.0) * img_w
    real_y1 = (n_y1 / 1000.0) * img_h
    real_x2 = (n_x2 / 1000.0) * img_w
    real_y2 = (n_y2 / 1000.0) * img_h

    x1, x2 = min(real_x1, real_x2), max(real_x1, real_x2)
    y1, y2 = min(real_y1, real_y2), max(real_y1, real_y2)
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = box_w * expand_ratio
    pad_y = box_h * expand_ratio

    return [
        int(max(0, x1 - pad_x)),
        int(max(0, y1 - pad_y)),
        int(min(img_w, x2 + pad_x)),
        int(min(img_h, y2 + pad_y)),
    ]


def crop_image(
    image_path: str,
    bbox_list: List[List[int]],
    expand_ratio: float = 0.1,
    min_pixel_size: int = 10,
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size
    cropped_items = []
    for bbox in bbox_list:
        if len(bbox) != 4:
            continue
        pixel_bbox = bbox_1000_to_pixel(bbox, img_w, img_h, expand_ratio)
        x1, y1, x2, y2 = pixel_bbox
        if x2 - x1 > min_pixel_size and y2 - y1 > min_pixel_size:
            cropped_items.append({
                "pred_bbox_1000": [int(v) for v in bbox[:4]],
                "pixel_bbox": pixel_bbox,
                "image": img.crop((x1, y1, x2, y2)),
            })
    return img, cropped_items


@dataclass
class VerifyResult:
    verify_score: float
    verification_reasoning: str
    verify_prompt: str
    error: str = ""


class VerifierClient:
    def __init__(
        self,
        verifier_url: str = DEFAULT_VERIFIER_URL,
        timeout: int = 120,
        temp_dir: str = "/tmp/self_verify_images",
        session: Optional[requests.Session] = None,
    ) -> None:
        self.verifier_url = verifier_url
        self.timeout = timeout
        self.temp_dir = temp_dir
        self.session = session or requests.Session()
        os.makedirs(self.temp_dir, exist_ok=True)

    def _save_temp_image(self, image: Image.Image, sample_idx: Any, bbox_idx: Any) -> str:
        filename = f"sample_{sample_idx}_bbox_{bbox_idx}_{uuid.uuid4().hex[:8]}.jpg"
        filepath = os.path.join(self.temp_dir, filename)
        image.save(filepath, format="JPEG", quality=90)
        return filepath

    def verify(self, image: Image.Image, user_query: str, sample_idx: Any, bbox_idx: Any) -> VerifyResult:
        verify_prompt = create_verify_prompt(user_query)
        temp_image_path = ""
        try:
            temp_image_path = self._save_temp_image(image, sample_idx, bbox_idx)
            payload = {
                "messages": [{"role": "user", "content": verify_prompt}],
                "image_path": temp_image_path,
                "completion": "",
                "temperature": 0.0,
            }
            response = self.session.post(self.verifier_url, json=payload, timeout=self.timeout)
            if response.status_code != 200:
                try:
                    os.remove(temp_image_path)
                except OSError:
                    pass
                return VerifyResult(
                    verify_score=0.0,
                    verification_reasoning="",
                    verify_prompt=verify_prompt,
                    error=f"Verifier HTTP {response.status_code}: {response.text}",
                )
            result = response.json()
            verification_text = result.get("verification_reasoning", "") or result.get("verification_text", "")
            api_reward = float(result.get("reward", 0.0))
            return VerifyResult(
                verify_score=parse_reward_from_response(verification_text, api_reward),
                verification_reasoning=verification_text,
                verify_prompt=verify_prompt,
            )
        except requests.exceptions.Timeout:
            return VerifyResult(0.0, "", verify_prompt, "Verifier request timed out")
        except requests.exceptions.ConnectionError:
            return VerifyResult(0.0, "", verify_prompt, "Cannot connect to verifier service")
        except Exception as exc:
            return VerifyResult(0.0, "", verify_prompt, f"Verifier error: {exc}")
        finally:
            if temp_image_path:
                try:
                    os.remove(temp_image_path)
                except OSError:
                    pass


class TraceWriter:
    def __init__(self, output_dir: str, run_id: Optional[str] = None) -> None:
        self.output_dir = Path(output_dir)
        self.run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.trace_path = self.output_dir / "trace.jsonl"
        self.original_dir = self.output_dir / "images" / "original"
        self.overlay_dir = self.output_dir / "images" / "overlay"
        self.crop_dir = self.output_dir / "images" / "crops"
        for path in (self.output_dir, self.original_dir, self.overlay_dir, self.crop_dir):
            path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _asset_name(self, sample_id: Any, suffix: str) -> str:
        safe_sample = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_id))
        return f"{self.run_id}_{safe_sample}_{uuid.uuid4().hex[:8]}{suffix}"

    def save_original(self, image_path: str, sample_id: Any) -> str:
        suffix = Path(image_path).suffix or ".jpg"
        out_path = self.original_dir / self._asset_name(sample_id, suffix)
        try:
            shutil.copyfile(image_path, out_path)
        except Exception:
            with Image.open(image_path).convert("RGB") as img:
                img.save(out_path)
        return str(out_path)

    def save_overlay(self, image: Image.Image, bboxes: List[List[int]], sample_id: Any) -> str:
        out_path = self.overlay_dir / self._asset_name(sample_id, ".jpg")
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        for idx, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            draw.rectangle((x1, y1, x2, y2), outline=(255, 64, 64), width=4)
            draw.text((x1 + 4, max(0, y1 - 16)), f"bbox {idx}", fill=(255, 64, 64))
        overlay.save(out_path, format="JPEG", quality=92)
        return str(out_path)

    def save_crop(self, image: Image.Image, sample_id: Any, bbox_idx: Any) -> str:
        safe_sample = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_id))
        filename = f"{self.run_id}_{safe_sample}_bbox_{bbox_idx}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = self.crop_dir / filename
        image.save(out_path, format="JPEG", quality=92)
        return str(out_path)

    def append(self, record: Dict[str, Any]) -> None:
        with self._lock:
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


class TraceSampler:
    def __init__(self, sample_rate: float = 0.0, max_records: int = 0, rank0_only: bool = True) -> None:
        self.sample_rate = max(0.0, min(1.0, sample_rate))
        self.max_records = max(0, max_records)
        self.rank0_only = rank0_only
        self.record_count = 0

    @classmethod
    def from_env(cls) -> "TraceSampler":
        try:
            sample_rate = float(os.getenv("REMOTEZERO_TRACE_SAMPLE_RATE", "0"))
        except ValueError:
            sample_rate = 0.0
        try:
            max_records = int(os.getenv("REMOTEZERO_TRACE_MAX_RECORDS", "0"))
        except ValueError:
            max_records = 0
        rank0_only = parse_env_bool(os.getenv("REMOTEZERO_TRACE_RANK0_ONLY"), True)
        return cls(sample_rate=sample_rate, max_records=max_records, rank0_only=rank0_only)

    def should_record(self) -> bool:
        if self.rank0_only and get_rank() != 0:
            return False
        if self.sample_rate <= 0:
            return False
        if self.max_records and self.record_count >= self.max_records:
            return False
        if random.random() > self.sample_rate:
            return False
        self.record_count += 1
        return True


class RemoteZeroTraceProcessor:
    def __init__(
        self,
        verifier_url: str = DEFAULT_VERIFIER_URL,
        timeout: int = 120,
        temp_dir: str = "/tmp/self_verify_images",
        area_penalty_weight: float = 0.5,
        area_penalty_threshold: float = 0.2,
        trace_writer: Optional[TraceWriter] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.area_penalty_weight = area_penalty_weight
        self.area_penalty_threshold = area_penalty_threshold
        self.trace_writer = trace_writer
        self.verifier = VerifierClient(verifier_url, timeout, temp_dir, session=session)

    def _base_record(self, sample_id: Any, image_path: str, query: str, completion: str) -> Dict[str, Any]:
        think, answer = split_completion(completion)
        return {
            "run_id": self.trace_writer.run_id if self.trace_writer else "",
            "sample_id": sample_id,
            "image_path": image_path,
            "query": query,
            "completion": completion,
            "think": think,
            "answer": answer,
            "pred_bboxes_1000": [],
            "pixel_bboxes": [],
            "crop_paths": [],
            "original_path": "",
            "overlay_path": "",
            "verify_prompt": [],
            "verification_reasoning": [],
            "verify_score": [],
            "area_ratio": [],
            "area_penalty": [],
            "bbox_reward": [],
            "final_reward": 0.0,
            "timestamp": utc_timestamp(),
            "error": "",
        }

    def _write_trace_assets(self, record: Dict[str, Any], image: Image.Image, verify_items: List[Dict[str, Any]]) -> None:
        if not self.trace_writer:
            return
        sample_id = record["sample_id"]
        try:
            record["original_path"] = self.trace_writer.save_original(record["image_path"], sample_id)
        except Exception as exc:
            record["error"] = (record["error"] + f"; original save error: {exc}").strip("; ")
        if record["pixel_bboxes"]:
            try:
                record["overlay_path"] = self.trace_writer.save_overlay(image, record["pixel_bboxes"], sample_id)
            except Exception as exc:
                record["error"] = (record["error"] + f"; overlay save error: {exc}").strip("; ")
        for idx, item in enumerate(verify_items):
            try:
                record["crop_paths"].append(self.trace_writer.save_crop(item["image"], sample_id, item.get("bbox_idx", idx)))
            except Exception as exc:
                record["crop_paths"].append("")
                record["error"] = (record["error"] + f"; crop save error: {exc}").strip("; ")
        self.trace_writer.append(record)

    def process_sample(
        self,
        completion: str,
        image_path: str,
        query: str,
        sample_id: Any,
        write_trace: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        record = self._base_record(sample_id, image_path, query, completion)

        if not image_path or not os.path.exists(image_path):
            record["error"] = f"Image file not found: {image_path}"
            if write_trace and self.trace_writer:
                self.trace_writer.append(record)
            return 0.0, record
        if not query:
            record["error"] = "Query is empty"
            if write_trace and self.trace_writer:
                self.trace_writer.append(record)
            return 0.0, record

        try:
            image = Image.open(image_path).convert("RGB")
            img_w, img_h = image.size
            img_area = float(img_w * img_h)
        except Exception as exc:
            record["error"] = f"Cannot open image: {exc}"
            if write_trace and self.trace_writer:
                self.trace_writer.append(record)
            return 0.0, record

        bbox_list = extract_bboxes(completion)
        record["pred_bboxes_1000"] = bbox_list

        verify_items: List[Dict[str, Any]] = []
        if not bbox_list:
            verify_items = [{"image": image.copy(), "pixel_bbox": [0, 0, img_w, img_h], "bbox_idx": 999}]
            verify_result = self.verifier.verify(image, query, sample_id, 999)
            final_reward = 1.0 - verify_result.verify_score
            record["pixel_bboxes"] = [[0, 0, img_w, img_h]]
            record["verify_prompt"].append(verify_result.verify_prompt)
            record["verification_reasoning"].append(verify_result.verification_reasoning)
            record["verify_score"].append(verify_result.verify_score)
            record["area_ratio"].append(1.0)
            record["area_penalty"].append(0.0)
            record["bbox_reward"].append(final_reward)
            record["final_reward"] = final_reward
            if verify_result.error:
                record["error"] = verify_result.error
            if write_trace:
                self._write_trace_assets(record, image, verify_items)
            return final_reward, record

        try:
            image, cropped_items = crop_image(image_path, bbox_list)
        except Exception as exc:
            record["error"] = f"Image crop failed: {exc}"
            if write_trace and self.trace_writer:
                self.trace_writer.append(record)
            return 0.0, record

        if not cropped_items:
            record["error"] = "No valid crop from predicted bboxes"
            if write_trace:
                self._write_trace_assets(record, image, [])
            return 0.0, record

        bbox_rewards = []
        for bbox_idx, item in enumerate(cropped_items):
            pixel_bbox = item["pixel_bbox"]
            verify_items.append({"image": item["image"], "pixel_bbox": pixel_bbox, "bbox_idx": bbox_idx})
            verify_result = self.verifier.verify(item["image"], query, sample_id, bbox_idx)
            x1, y1, x2, y2 = pixel_bbox
            bbox_area = float(max(0, x2 - x1) * max(0, y2 - y1))
            area_ratio = bbox_area / (img_area + 1e-6)
            penalty = self.area_penalty_weight * max(0.0, area_ratio - self.area_penalty_threshold)
            bbox_reward = max(0.0, verify_result.verify_score - penalty)
            bbox_rewards.append(bbox_reward)

            record["pixel_bboxes"].append(pixel_bbox)
            record["verify_prompt"].append(verify_result.verify_prompt)
            record["verification_reasoning"].append(verify_result.verification_reasoning)
            record["verify_score"].append(verify_result.verify_score)
            record["area_ratio"].append(area_ratio)
            record["area_penalty"].append(penalty)
            record["bbox_reward"].append(bbox_reward)
            if verify_result.error:
                record["error"] = (record["error"] + f"; bbox {bbox_idx}: {verify_result.error}").strip("; ")

        final_reward = max(bbox_rewards) if bbox_rewards else 0.0
        record["final_reward"] = final_reward
        if write_trace:
            self._write_trace_assets(record, image, verify_items)
        return final_reward, record
