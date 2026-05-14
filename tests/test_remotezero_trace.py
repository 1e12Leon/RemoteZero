import json

import requests
from PIL import Image

from custom.remotezero_trace import (
    RemoteZeroTraceProcessor,
    TraceWriter,
    crop_image,
    extract_bboxes,
)


def test_extract_bboxes_from_remotezero_completion():
    assert extract_bboxes("<think>x</think><answer>[100, 200, 300, 400]</answer>") == [[100, 200, 300, 400]]
    assert extract_bboxes("<thinking>x</thinking><answer>[[1,2,3,4], [5.5,6,7,8]]</answer>") == [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]
    assert extract_bboxes("<think>none</think><answer>[]</answer>") == []
    assert extract_bboxes("[10, 20, 30, 40]") == [[10, 20, 30, 40]]


def test_crop_image_converts_1000_coords_and_expands(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (100, 200), "white").save(image_path)

    _, crops = crop_image(str(image_path), [[100, 100, 300, 300]])

    assert len(crops) == 1
    assert crops[0]["pixel_bbox"] == [8, 16, 32, 64]
    assert crops[0]["image"].size == (24, 48)


def test_trace_written_when_verifier_is_unavailable(tmp_path):
    class FailingSession:
        def post(self, *args, **kwargs):
            raise requests.exceptions.ConnectionError()

    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)
    writer = TraceWriter(str(tmp_path / "trace"))
    processor = RemoteZeroTraceProcessor(
        trace_writer=writer,
        temp_dir=str(tmp_path / "verify_tmp"),
        session=FailingSession(),
    )

    reward, record = processor.process_sample(
        completion="<think>x</think><answer>[100,100,500,500]</answer>",
        image_path=str(image_path),
        query="Find the building",
        sample_id="sample-1",
        write_trace=True,
    )

    assert reward == 0.0
    assert "Cannot connect" in record["error"]
    lines = writer.trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["sample_id"] == "sample-1"
    assert saved["crop_paths"][0]
    assert saved["overlay_path"]
