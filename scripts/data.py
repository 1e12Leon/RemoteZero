"""Input files and the image/query-only view used for policy training."""

import json
from pathlib import Path

from custom.remotezero_trace import extract_image_path, extract_query


def load_json_rows(path: Path):
    with path.open(encoding="utf-8") as fh:
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in fh if line.strip()]
        else:
            rows = json.load(fh)
            if isinstance(rows, dict):
                rows = next((rows[k] for k in ("data", "samples", "examples")
                             if isinstance(rows.get(k), list)), [rows])
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty dataset in {path}")
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: record {index} must be a JSON object")
        image = extract_image_path(row)
        if image:
            row["raw_image"] = str((path.parent / image).resolve())
    return rows


def prepare_queries(source: Path, destination: Path, min_count=1):
    """Only pass one local image and its user query to Swift, even on annotated data."""
    rows = load_json_rows(source)
    if len(rows) < min_count:
        raise ValueError(f"Need at least {min_count} queries for a complete rollout batch")
    for index, row in enumerate(rows, 1):
        image, query = extract_image_path(row), extract_query(row)
        if not image or not Path(image).is_file() or not query:
            raise ValueError(f"{source}: missing image or user query at record {index}")
        rows[index - 1] = {
            "images": [image],
            "messages": [{"role": "user", "content": "<image>" + query}],
            "raw_image": image,
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as out:
        for sample in rows:
            print(json.dumps(sample, ensure_ascii=False), file=out)
    return len(rows)
