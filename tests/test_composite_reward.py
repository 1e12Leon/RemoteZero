import math

import pytest


pytest.importorskip("PIL")

from PIL import Image

from custom.custom_plugin_composite import CompositeSelfVerifyReward


class MockVerifierClient:
    def __init__(self, scores=None):
        self.scores = scores or {}
        self.calls = []

    def verify_batch(self, items, user_query):
        self.calls.append((items, user_query))
        results = []
        for item in items:
            prob = self.scores.get(item["item_id"], 0.8 if item["item_id"] == "pos" else 0.2)
            results.append({
                "item_id": item["item_id"],
                "yes_prob": prob,
                "yes_logprob": math.log(max(prob, 1e-6)),
                "verification_reasoning": "<answer>Yes</answer>" if prob > 0.5 else "<answer>No</answer>",
                "finish_reason": "stop",
                "error": "",
            })
        return results


def test_composite_reward_uses_single_verifier_view(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)
    verifier = MockVerifierClient({"pos": 0.8})
    reward_fn = CompositeSelfVerifyReward(
        verifier_client=verifier,
        temp_dir=str(tmp_path / "tmp"),
        coord_mode="pixel",
        area_penalty_weight=0.0,
    )

    reward, record = reward_fn.score_completion(
        "<think>locate</think><answer>[20, 20, 50, 50]</answer>",
        str(image_path),
        "Find the target",
        "sample",
    )

    assert reward == pytest.approx(math.log(0.8))
    assert len(verifier.calls) == 1
    assert len(verifier.calls[0][0]) == 1
    detail = record["box_scores"][0]
    assert detail["pos_prob"] == 0.8
    assert detail["pos_logprob"] == pytest.approx(math.log(0.8))
    assert detail["crop_box"]
    assert detail["area_penalty"] == 0.0
    assert detail["raw_reward"] == pytest.approx(math.log(0.8))
    assert detail["reward"] == pytest.approx(math.log(0.8))
    assert detail["composite_path"]
    assert Image.open(detail["composite_path"]).size[0] > 100


def test_composite_reward_subtracts_area_penalty(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)
    reward_fn = CompositeSelfVerifyReward(
        verifier_client=MockVerifierClient({"pos": 0.8}),
        temp_dir=str(tmp_path / "tmp"),
        coord_mode="pixel",
        area_penalty_weight=0.5,
        area_penalty_threshold=0.2,
    )

    reward, record = reward_fn.score_completion(
        "<think>locate</think><answer>[0, 0, 80, 80]</answer>",
        str(image_path),
        "Find the target",
        "sample_area",
    )

    expected_penalty = 0.5 * (0.64 - 0.2)
    assert record["box_scores"][0]["area_penalty"] == pytest.approx(expected_penalty)
    assert reward == pytest.approx(math.log(0.8) - expected_penalty)


def test_multiple_boxes_take_max_reward(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)

    class OrderedVerifier(MockVerifierClient):
        def __init__(self):
            super().__init__()
            self.index = 0

        def verify_batch(self, items, user_query):
            probs = [0.2, 0.9]
            prob = probs[self.index]
            self.index += 1
            return [{
                "item_id": "pos",
                "yes_prob": prob,
                "yes_logprob": math.log(prob),
                "verification_reasoning": "<answer>Yes</answer>",
                "finish_reason": "stop",
                "error": "",
            }]

    reward_fn = CompositeSelfVerifyReward(
        verifier_client=OrderedVerifier(),
        temp_dir=str(tmp_path / "tmp"),
        coord_mode="pixel",
        area_penalty_weight=0.0,
    )

    reward, record = reward_fn.score_completion(
        "<think>locate</think><answer>[[10, 10, 30, 30], [40, 40, 70, 70]]</answer>",
        str(image_path),
        "Find the target",
        "sample_multi",
    )

    assert len(record["box_scores"]) == 2
    assert reward == pytest.approx(math.log(0.9))


def test_empty_box_reward_uses_inverse_full_image_probability(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)
    verifier = MockVerifierClient({"full": 0.2})
    reward_fn = CompositeSelfVerifyReward(
        verifier_client=verifier,
        temp_dir=str(tmp_path / "tmp"),
        coord_mode="pixel",
    )

    reward, record = reward_fn.score_completion(
        "<think>none</think><answer>[]</answer>",
        str(image_path),
        "Find the target",
        "sample_empty",
    )

    assert reward == pytest.approx(0.8)
    assert record["final_reward"] == pytest.approx(0.8)
    assert "messages" in verifier.calls[0][0][0]
