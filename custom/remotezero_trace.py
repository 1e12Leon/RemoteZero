"""Single-region RemoteZero verification, area regularization and optional training traces."""

import base64
import json
import math
import os
import random
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image, ImageDraw


DEFAULT_VERIFIER_URL = "http://127.0.0.1:8000/verify"
DEFAULT_CROP_EXPAND_RATIO = 0.15
QWEN_MAX_ASPECT_RATIO = 200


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


def split_completion(completion: str) -> Tuple[str, str]:
    """Remove a leading reasoning trace before interpreting the final answer."""
    text = completion.strip()
    thought = re.match(r"<(think|thinking)>(.*?)</\1>", text, re.DOTALL | re.IGNORECASE)
    if thought:
        text = text[thought.end():].strip()
    answer = re.fullmatch(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    return (thought[2].strip() if thought else "", answer[1].strip() if answer else text)


def extract_bboxes(completion: str) -> List[List[float]]:
    """Accept one [x1, y1, x2, y2] or [[x1, y1, x2, y2]] in [0, 1000]."""
    _, answer = split_completion(completion)
    return _parse_answer(answer)


def _parse_answer(answer: str) -> List[List[float]]:
    try:
        box = json.loads(answer)
    except (ValueError, RecursionError):
        return []
    if isinstance(box, list) and len(box) == 1:
        box = box[0]
    if not isinstance(box, list) or len(box) != 4:
        return []
    if not all(type(v) in (int, float) and 0 <= v <= 1000 for v in box):
        return []
    x1, y1, x2, y2 = box
    return [box] if x1 < x2 and y1 < y2 else []


def create_verify_prompt(user_query: str) -> str:
    return (
        f"User query: {user_query}\n\n"
        "Does the region shown in this image satisfy the user query? "
        "Answer only Yes or No."
    )


def extract_image_path(row: Dict[str, Any]) -> str:
    for key in ("raw_image", "image_path", "img_path", "image", "images"):
        image = row.get(key)
        if isinstance(image, (list, tuple)):
            if len(image) > 1:
                raise ValueError("RemoteZero expects one image per query")
            image = image[0] if image else None
        if isinstance(image, dict):
            image = image.get("path")
        if isinstance(image, (str, Path)) and image:
            return str(image)
    return ""


def extract_query(row: Dict[str, Any]) -> str:
    query = row.get("query")
    if not isinstance(query, str) or not query.strip():
        for message in reversed(row.get("messages") or []):
            if message.get("role") == "user":
                query = message.get("content")
                if isinstance(query, list):
                    query = "\n".join(part["text"] for part in query if part.get("type") == "text")
                break
    return query.replace("<image>", "").strip() if isinstance(query, str) else ""


def bbox_1000_to_pixel(
    bbox: List[float],
    img_w: int,
    img_h: int,
    expand_ratio: float = DEFAULT_CROP_EXPAND_RATIO,
) -> List[int]:
    """Pad each side, clip to the image and round outward for PIL's half-open crop."""
    x1, y1, x2, y2 = bbox
    dx = (x2 - x1) * expand_ratio
    dy = (y2 - y1) * expand_ratio
    return [
        math.floor(max(0, x1 - dx) * img_w / 1000),
        math.floor(max(0, y1 - dy) * img_h / 1000),
        math.ceil(min(1000, x2 + dx) * img_w / 1000),
        math.ceil(min(1000, y2 + dy) * img_h / 1000),
    ]


def crop_image(
    image_path: str,
    bbox_list: List[List[float]],
    expand_ratio: float = DEFAULT_CROP_EXPAND_RATIO,
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    crops = []
    for bbox in bbox_list:
        crop_box = bbox_1000_to_pixel(bbox, *image.size, expand_ratio)
        crops.append({
            "pred_bbox_1000": bbox,
            "pixel_bbox": crop_box,
            "image": image.crop(crop_box),
        })
    return image, crops


class VerifierClient:
    """Send lossless crop bytes to the verifier. Service failures are not training labels."""

    def __init__(self, verifier_url: str, timeout: int, session: Optional[requests.Session] = None):
        self.verifier_url = verifier_url
        self.timeout = timeout
        self.session = session or requests.Session()

    def verify(self, image: Image.Image, query: str) -> Tuple[float, str]:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        payload = {"image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"), "query": query}
        response = self.session.post(self.verifier_url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or result.get("error") or result.get("finish_reason") == "error":
            raise ValueError("Verifier returned an error response")
        score = result.get("reward")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("Expected a numeric verifier probability in [0, 1]")
        answer = result.get("verification_reasoning")
        if not isinstance(answer, str):
            raise ValueError("Expected verifier response field 'verification_reasoning' to be a string")
        return float(score), answer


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
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 64, 64), width=4)
            draw.text((x1 + 4, max(0, y1 - 16)), f"bbox {idx}", fill=(255, 64, 64))
        overlay.save(out_path, format="JPEG", quality=92)
        return str(out_path)

    def save_crop(self, image: Image.Image, sample_id: Any, bbox_idx: Any) -> str:
        safe_sample = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_id))
        filename = f"{self.run_id}_{safe_sample}_bbox_{bbox_idx}_{uuid.uuid4().hex[:8]}.png"
        out_path = self.crop_dir / filename
        image.save(out_path, format="PNG")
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


def _setting(value: Optional[float], name: str, default: float) -> float:
    result = float(value if value is not None else os.getenv(name, default))
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


class RemoteZeroTraceProcessor:
    def __init__(
        self,
        verifier_url: Optional[str] = None,
        timeout: int = 120,
        temp_dir: Optional[str] = None,
        area_penalty_weight: Optional[float] = None,
        area_penalty_threshold: Optional[float] = None,
        trace_writer: Optional[TraceWriter] = None,
        session: Optional[requests.Session] = None,
        crop_expand_ratio: Optional[float] = None,
    ) -> None:
        # temp_dir is accepted for callers of the original trace API. Crops stay in memory.
        self.area_penalty_weight = _setting(area_penalty_weight, "REMOTEZERO_AREA_WEIGHT", 0.5)
        self.area_penalty_threshold = _setting(area_penalty_threshold, "REMOTEZERO_AREA_THRESHOLD", 0.2)
        if self.area_penalty_threshold > 1:
            raise ValueError("REMOTEZERO_AREA_THRESHOLD must be in [0, 1]")
        self.crop_expand_ratio = _setting(
            crop_expand_ratio, "REMOTEZERO_CROP_EXPAND_RATIO", DEFAULT_CROP_EXPAND_RATIO
        )
        self.trace_writer = trace_writer
        url = verifier_url or os.getenv("REMOTEZERO_VERIFIER_URL", DEFAULT_VERIFIER_URL)
        self.verifier = VerifierClient(url, timeout, session)

    def process_sample(
        self,
        completion: str,
        image_path: str,
        query: str,
        sample_id: Any,
        write_trace: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        if not query or not image_path:
            raise ValueError(f"Sample {sample_id} requires an image path and a query")
        if not Path(image_path).is_file():
            raise FileNotFoundError(image_path)
        think, answer = split_completion(completion)
        boxes = _parse_answer(answer)
        record = {
            "run_id": self.trace_writer.run_id if self.trace_writer else "",
            "sample_id": sample_id,
            "image_path": str(image_path),
            "query": query,
            "completion": completion,
            "think": think,
            "answer": answer,
            "pred_bboxes_1000": boxes,
            "pixel_bboxes": [],
            "pred_pixel_bboxes": [],
            "crop_paths": [],
            "original_path": "",
            "overlay_path": "",
            "verify_prompt": [],
            "verification_reasoning": [],
            "verify_score": [],
            "area_ratio": [],
            "area_penalty": [],
            "bbox_reward": [],
            "final_reward": None,
            "timestamp": utc_timestamp(),
            "error": "",
        }
        writer = self.trace_writer if write_trace else None

        def invalid_prediction(reason: str) -> Tuple[float, Dict[str, Any]]:
            # The paper defines the objective for one valid region only. Assign its
            # lower bound to invalid generations so they cannot beat a valid box.
            reward = -self.area_penalty_weight * (1 - self.area_penalty_threshold)
            record.update(final_reward=reward, error=reason)
            if writer:
                writer.append(record)
            return reward, record

        if not boxes:
            return invalid_prediction("Expected one valid bounding box")

        image, crops = crop_image(image_path, boxes, self.crop_expand_ratio)
        crop = crops[0]
        short_side, long_side = sorted(crop["image"].size)
        if short_side == 0 or long_side > QWEN_MAX_ASPECT_RATIO * short_side:
            return invalid_prediction("Crop dimensions are unsupported by the Qwen image processor")
        # Compute area in the original normalized coordinate system. Padding and
        # pixel rounding affect the verifier input only (Eqs. 5, 7 and 9).
        x1, y1, x2, y2 = boxes[0]
        ratio = (x2 - x1) * (y2 - y1) / 1_000_000
        penalty = self.area_penalty_weight * max(0.0, ratio - self.area_penalty_threshold)
        record.update(
            pixel_bboxes=[crop["pixel_bbox"]],
            pred_pixel_bboxes=[bbox_1000_to_pixel(boxes[0], *image.size, 0)],
            verify_prompt=[create_verify_prompt(query)],
            area_ratio=[ratio],
            area_penalty=[penalty],
        )
        if writer:
            record["original_path"] = writer.save_original(image_path, sample_id)
            record["overlay_path"] = writer.save_overlay(image, record["pred_pixel_bboxes"], sample_id)
            record["crop_paths"] = [writer.save_crop(crop["image"], sample_id, 0)]
        try:
            score, decision = self.verifier.verify(crop["image"], query)
        except (requests.RequestException, ValueError) as exc:
            if writer:
                record["error"] = str(exc)
                writer.append(record)
            raise RuntimeError(f"Verifier failure for sample {sample_id}: {exc}") from exc

        reward = score - penalty
        record.update(
            verification_reasoning=[decision], verify_score=[score], bbox_reward=[reward], final_reward=reward
        )
        if writer:
            writer.append(record)
        return reward, record
