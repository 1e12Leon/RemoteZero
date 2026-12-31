"""RemoteZero's single, label-free reward for ms-swift GRPO."""

import os
from typing import List, Optional

from swift.rewards import ORM, orms

if __package__:
    from . import remotezero_trace as trace
else:  # ms-swift loads --external_plugins by filename.
    import remotezero_trace as trace


class SelfVerifyReward(ORM):
    def __init__(
        self,
        args=None,
        verifier_url: Optional[str] = None,
        timeout: int = 120,
        area_penalty_weight: Optional[float] = None,
        area_penalty_threshold: Optional[float] = None,
        crop_expand_ratio: Optional[float] = None,
        trace_enabled: Optional[bool] = None,
        trace_dir: Optional[str] = None,
    ) -> None:
        super().__init__(args=args)
        self.trace_sampler = trace.TraceSampler.from_env()
        if trace_enabled is None:
            trace_enabled = trace.parse_env_bool(os.getenv("REMOTEZERO_TRACE_ENABLE"))
        writer = None
        if trace_enabled:
            if "REMOTEZERO_TRACE_SAMPLE_RATE" not in os.environ:
                self.trace_sampler.sample_rate = 1.0
            output_dir = getattr(args, "output_dir", None) or "outputs"
            writer = trace.TraceWriter(
                trace_dir or os.getenv("REMOTEZERO_TRACE_DIR") or os.path.join(output_dir, "remotezero_trace")
            )
        self.trace_processor = trace.RemoteZeroTraceProcessor(
            verifier_url=verifier_url,
            timeout=timeout,
            area_penalty_weight=area_penalty_weight,
            area_penalty_threshold=area_penalty_threshold,
            crop_expand_ratio=crop_expand_ratio,
            trace_writer=writer,
        )

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        # Only image and user-query fields are eligible for verification. Neither
        # solution annotations nor previous assistant messages affect the score.
        columns = ("raw_image", "image_path", "img_path", "image", "images", "query", "messages")
        inputs = {key: kwargs[key] for key in columns if key in kwargs}
        for key, values in inputs.items():
            if not isinstance(values, (list, tuple)) or len(values) != len(completions):
                raise ValueError(f"Expected one {key} entry per completion")

        step = getattr(kwargs.get("trainer_state"), "global_step", "na")
        rewards = []
        for index, completion in enumerate(completions):
            row = {key: values[index] for key, values in inputs.items()}
            reward, _ = self.trace_processor.process_sample(
                completion=completion,
                image_path=trace.extract_image_path(row),
                query=trace.extract_query(row),
                sample_id=f"rank{trace.get_rank()}_step{step}_sample{index}",
                write_trace=self.trace_processor.trace_writer is not None and self.trace_sampler.should_record(),
            )
            rewards.append(reward)
        return rewards


orms["self_verify_reward"] = SelfVerifyReward
