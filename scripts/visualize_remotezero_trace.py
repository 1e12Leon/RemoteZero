#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from custom.remotezero_trace import (  # noqa: E402
    DEFAULT_VERIFIER_URL,
    RemoteZeroTraceProcessor,
    TraceWriter,
    extract_image_path,
    extract_query,
)


def load_json_rows(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ("data", "samples", "examples"):
            value = data.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
        return [data]
    raise ValueError(f"Unsupported dataset JSON shape: {path}")


def parse_indices(raw: str) -> Optional[List[int]]:
    if not raw:
        return None
    indices = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        indices.append(int(part))
    return indices


def select_rows(rows: List[Dict[str, Any]], sample_indices: Optional[List[int]], limit: int) -> List[Dict[str, Any]]:
    if sample_indices is not None:
        rows = [rows[i] for i in sample_indices if 0 <= i < len(rows)]
    if limit > 0:
        rows = rows[:limit]
    return rows


def build_single_image_row(args: argparse.Namespace) -> Dict[str, Any]:
    row = {"image_path": args.image, "query": args.query}
    if args.completion:
        row["completion"] = args.completion
    return row


def get_completion_from_row(row: Dict[str, Any], completion_field: str) -> str:
    value = row.get(completion_field)
    if isinstance(value, str):
        return value
    for key in ("completion", "response", "answer", "output"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


class PolicyInferencer:
    def __init__(self, model: str, model_type: Optional[str], max_tokens: int, temperature: float) -> None:
        from swift import RequestConfig, TransformersEngine

        kwargs = {"model": model}
        if model_type:
            kwargs["model_type"] = model_type
        try:
            self.engine = TransformersEngine(**kwargs)
        except TypeError:
            fallback_kwargs = {"model_id_or_path": model}
            if model_type:
                fallback_kwargs["model_type"] = model_type
            self.engine = TransformersEngine(**fallback_kwargs)
        self.request_config = RequestConfig(max_tokens=max_tokens, temperature=temperature)

    def infer(self, image_path: str, query: str) -> str:
        input_data = {
            "messages": [{"role": "user", "content": query}],
            "images": [image_path],
        }
        response_list = self.engine.infer([input_data], self.request_config)
        if not response_list:
            return ""
        return response_list[0].choices[0].message.content


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record RemoteZero policy inference, crop, verification, and reward traces."
    )
    parser.add_argument("--model", default="", help="Policy model path or id. Required unless --skip-infer is set.")
    parser.add_argument("--model-type", default="", help="Optional ms-swift model_type, e.g. qwen3_vl.")
    parser.add_argument("--dataset", default="", help="JSON/JSONL dataset path.")
    parser.add_argument("--image", default="", help="Single image path.")
    parser.add_argument("--query", default="", help="Single image query, or override query for all rows.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of rows to process. 0 means all rows.")
    parser.add_argument("--sample-indices", default="", help="Comma-separated row indices from --dataset.")
    parser.add_argument("--completion-field", default="completion", help="Field used with --skip-infer.")
    parser.add_argument("--completion", default="", help="Inline completion used with --skip-infer for one image.")
    parser.add_argument("--skip-infer", action="store_true", help="Use existing completions instead of loading policy.")
    parser.add_argument("--verifier-url", default=DEFAULT_VERIFIER_URL, help="Verifier service URL.")
    parser.add_argument("--output-dir", required=True, help="Directory for trace.jsonl and image assets.")
    parser.add_argument("--timeout", type=int, default=120, help="Verifier request timeout in seconds.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Policy generation max tokens.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Policy generation temperature.")
    parser.add_argument("--area-penalty-weight", type=float, default=0.5)
    parser.add_argument("--area-penalty-threshold", type=float, default=0.2)
    return parser


def main() -> None:
    parser = make_arg_parser()
    args = parser.parse_args()

    if not args.dataset and not args.image:
        parser.error("Provide --dataset or --image.")
    if args.image and not args.query:
        parser.error("Provide --query with --image.")
    if not args.skip_infer and not args.model:
        parser.error("Provide --model unless --skip-infer is set.")

    if args.dataset:
        rows = load_json_rows(Path(args.dataset))
        rows = select_rows(rows, parse_indices(args.sample_indices), args.limit)
    else:
        rows = [build_single_image_row(args)]

    writer = TraceWriter(args.output_dir)
    processor = RemoteZeroTraceProcessor(
        verifier_url=args.verifier_url,
        timeout=args.timeout,
        temp_dir=str(Path(args.output_dir) / "tmp_verify"),
        area_penalty_weight=args.area_penalty_weight,
        area_penalty_threshold=args.area_penalty_threshold,
        trace_writer=writer,
    )
    inferencer = None if args.skip_infer else PolicyInferencer(
        args.model,
        args.model_type or None,
        args.max_tokens,
        args.temperature,
    )

    processed = 0
    for idx, row in enumerate(rows):
        image_path = extract_image_path(row)
        query = args.query or extract_query(row)
        completion = get_completion_from_row(row, args.completion_field) if args.skip_infer else ""
        if args.skip_infer and args.completion:
            completion = args.completion
        if not args.skip_infer and inferencer is not None:
            completion = inferencer.infer(image_path, query)

        sample_id = row.get("sample_id") or row.get("id") or row.get("image_id") or idx
        reward, record = processor.process_sample(
            completion=completion,
            image_path=image_path,
            query=query,
            sample_id=sample_id,
            write_trace=True,
        )
        processed += 1
        status = "ok" if not record.get("error") else f"error: {record['error']}"
        print(f"[{processed}/{len(rows)}] sample={sample_id} reward={reward:.6f} {status}")

    print(f"Trace written to: {writer.trace_path}")
    print(f"Image assets written under: {writer.output_dir / 'images'}")


if __name__ == "__main__":
    main()
