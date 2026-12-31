#!/usr/bin/env python
"""Evaluate one target per query using unpadded boxes, SAM2 or precomputed masks."""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from custom.remotezero_trace import extract_bboxes, extract_image_path, extract_query
from scripts.data import load_json_rows
from scripts.visualize_remotezero_trace import PolicyInferencer


class Sam2Segmenter:
    """Prompt a frozen SAM2 model with one unpadded prediction on the original image."""

    def __init__(self, checkpoint):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.processor = Sam2Processor.from_pretrained(checkpoint)
        self.model = Sam2Model.from_pretrained(checkpoint).eval().requires_grad_(False)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")

    def predict(self, image_path, box):
        import torch

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        pixel_box = [value * length / 1000 for value, length in zip(box, image.size * 2)]
        with torch.inference_mode():
            inputs = self.processor(images=image, input_boxes=[[pixel_box]], return_tensors="pt")
            output = self.model(
                pixel_values=inputs["pixel_values"].to(self.model.device),
                input_boxes=inputs["input_boxes"].to(self.model.device),
                multimask_output=False,
            )
            if not torch.isfinite(output.pred_masks).all():
                raise RuntimeError("SAM2 returned non-finite mask logits")
            masks = self.processor.post_process_masks(output.pred_masks, inputs["original_sizes"])
            # One image, one box prompt, one mask.
            return Image.fromarray(masks[0][0, 0].cpu().numpy()).convert("L")


class InvalidSample(ValueError):
    """Data or prediction errors count as misses. Model errors must abort evaluation."""


def box_iou(target, prediction):
    """Continuous XYXY coordinates in the same normalized image space."""
    x1, y1, x2, y2 = target
    a1, b1, a2, b2 = prediction
    width = max(0, min(x2, a2) - max(x1, a1))
    height = max(0, min(y2, b2) - max(y1, b1))
    intersection = width * height
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union else 0.0


def read_mask(base_dir, path):
    try:
        with Image.open(base_dir / path) as image:
            return image.convert("L").point(lambda value: 255 if value else 0)
    except (TypeError, OSError, ValueError) as exc:
        raise InvalidSample(f"Cannot read mask {path!r}: {exc}") from exc


def mask_iou(target, prediction):
    if target.size != prediction.size:
        raise InvalidSample("Mask dimensions differ")
    if not target.getbbox():
        raise InvalidSample("Empty target mask")
    intersection = ImageChops.darker(target, prediction).histogram()[255]
    union = ImageChops.lighter(target, prediction).histogram()[255]
    return intersection / union


def score_prediction(row, result, inferencer, segmenter, base_dir):
    if inferencer is not None or segmenter is not None:
        path = extract_image_path(row)
        if not path:
            raise InvalidSample("Missing image")
        result["image_path"] = str(base_dir / path)
    if inferencer is None:
        completion = row.get("completion")
    else:
        # The policy only receives the image and user query, never the annotated row.
        query = extract_query(row)
        if not query:
            raise InvalidSample("Missing user query")
        completion = inferencer.infer(result["image_path"], query)

    result["completion"] = completion
    target_key = "mask" if segmenter is not None else "bbox"
    result[target_key] = row.get(target_key)
    boxes = extract_bboxes(completion) if isinstance(completion, str) else []
    result["predicted_bbox"] = boxes[0] if boxes else None
    if not boxes:
        raise InvalidSample("Expected one valid predicted bbox")
    if segmenter is not None:
        prediction = segmenter.predict(result["image_path"], boxes[0])
        return mask_iou(read_mask(base_dir, result["mask"]), prediction)

    target = result["bbox"]
    if not isinstance(target, list) or len(target) != 4 or not extract_bboxes(json.dumps(target)):
        raise InvalidSample("Expected one valid normalized target bbox")
    return box_iou(target, boxes[0])


def evaluate(rows, *, inferencer=None, segmenter=None, mask_mode=False, base_dir=Path(".")):
    """Use every row in the denominator. Summaries are percentages, per-row IoUs are fractions."""
    if not rows:
        raise ValueError("Empty evaluation dataset")
    results = []
    for index, row in enumerate(rows):
        result = {"index": index, "id": row.get("id", index), "error": ""}
        try:
            if mask_mode:
                result.update(mask=row.get("mask"), predicted_mask=row.get("predicted_mask"))
                iou = mask_iou(read_mask(base_dir, result["mask"]), read_mask(base_dir, result["predicted_mask"]))
            else:
                iou = score_prediction(row, result, inferencer, segmenter, base_dir)
        except InvalidSample as exc:
            iou = 0.0
            result["error"] = str(exc) or type(exc).__name__
        result.update(iou=iou, hit=iou >= 0.5)
        results.append(result)

    count = len(results)
    accuracy = 100 * sum(item["hit"] for item in results) / count
    summary = {
        "count": count,
        "invalid": sum(bool(item["error"]) for item in results),
        "Acc@0.5": accuracy,
        "Pr@0.5": accuracy,
        "mIoU": 100 * sum(item["iou"] for item in results) / count,
    }
    return summary, results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="JSON array or JSONL file")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Merged policy checkpoint for box prediction")
    mode.add_argument("--from-completions", action="store_true", help="Read predictions from each row's completion")
    mode.add_argument("--mask-mode", action="store_true", help="Compare mask and predicted_mask image paths")
    parser.add_argument("--sam2", help="SAM2 Hugging Face ID or local path to turn predicted boxes into masks")
    parser.add_argument("--model-type", default="qwen3_vl")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output", type=Path, help="Optional per-example JSONL file")
    args = parser.parse_args(argv)
    if args.sam2 is not None and args.mask_mode:
        parser.error("--sam2 requires --model or --from-completions")
    if args.output and args.output.resolve() == args.dataset.resolve():
        parser.error("Choose an output path different from the dataset")
    rows = load_json_rows(args.dataset)
    inferencer = None
    if args.model is not None:
        inferencer = PolicyInferencer(args.model, args.model_type, args.max_tokens, args.temperature)
    segmenter = Sam2Segmenter(args.sam2) if args.sam2 is not None else None
    summary, results = evaluate(
        rows, inferencer=inferencer, segmenter=segmenter,
        mask_mode=args.mask_mode, base_dir=args.dataset.resolve().parent,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            for result in results:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
