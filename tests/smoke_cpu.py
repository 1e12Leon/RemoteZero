"""Offline integration check. Run separately with python -m tests.smoke_cpu.

A random tiny Qwen3-VL sees a synthetic image. Two complete boxes are the only
allowed generation tokens, so GRPO can learn from area penalties in two CPU
steps. The result checks that the training interfaces work together.
"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

BOXES = ("[100,100,260,260]", "[0,0,1000,1000]")
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message.role }}\n"
    "{% for item in message.content %}"
    "{% if item.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ item.text }}{% endif %}{% endfor %}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def save_tiny_model(path):
    import transformers as hf
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokens = ["<|endoftext|>", "Yes", "No", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>",
              "<|vision_end|>", "assistant", "user", "<|im_start|>", "<|im_end|>", *BOXES]
    vocab = {word: i for i, word in enumerate(tokens)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token=tokens[0]))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = hf.Qwen2TokenizerFast(tokenizer_object=backend, additional_special_tokens=tokens[3:7] + tokens[9:11])
    processor = hf.Qwen3VLProcessor(
        image_processor=hf.Qwen2VLImageProcessorFast(patch_size=16),
        video_processor=hf.Qwen3VLVideoProcessor(),
        tokenizer=tokenizer, chat_template=CHAT_TEMPLATE,
    )
    processor.save_pretrained(path)
    config = hf.Qwen3VLConfig(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, vocab_size=len(tokenizer), pad_token_id=0,
                         rope_scaling=dict(rope_type="default", mrope_section=[2, 1, 1])),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=16,
                           out_hidden_size=32, deepstack_visual_indexes=[0], num_position_embeddings=64),
        image_token_id=3, video_token_id=4, vision_start_token_id=5, vision_end_token_id=6,
    )
    model = hf.AutoModelForImageTextToText.from_config(config)
    model.generation_config.suppress_tokens = [i for word, i in vocab.items() if word not in BOXES]
    model.save_pretrained(path)


def cpu_args(path):
    from scripts.train import training_command

    # Reuse the production command, dropping the launcher and GPU-only ZeRO.
    command = training_command(path / "policy", path / "inputs.jsonl", path / "train", 1)
    args = command[command.index("rlhf") + 1:]
    index = args.index("--deepspeed")
    del args[index:index + 2]
    for flag, value in (
        ("--torch_dtype", "float32"), ("--bf16", "false"), ("--num_train_epochs", "1"),
        ("--max_completion_length", "1"), ("--gradient_accumulation_steps", "1"),
        ("--per_device_train_batch_size", "4"), ("--steps_per_generation", "1"),
    ):
        args[args.index(flag) + 1] = value
    return args + ["--use_cpu", "true", "--max_steps", "2", "--dataloader_num_workers", "0",
                   "--dataloader_pin_memory", "false"]


def run(path):
    import torch
    from fastapi.testclient import TestClient
    from PIL import Image
    from safetensors.torch import load_file
    from swift.pipelines import export_main, rlhf_main
    from swift.template.templates.qwen import Qwen3VLTemplate

    import server
    from scripts.data import prepare_queries
    from scripts.train import check_merged, last_adapter, merge_command
    from scripts.visualize_remotezero_trace import PolicyInferencer

    torch.manual_seed(21)
    torch.set_num_threads(1)
    policy, merged = path / "policy", path / "merged"
    save_tiny_model(policy)
    image = path / "image.png"
    Image.new("RGB", (64, 64), "white").save(image)
    rows = [{"images": [image.name], "query": f"Locate object {i}"} for i in range(16)]
    (path / "data.json").write_text(json.dumps(rows))
    prepare_queries(path / "data.json", path / "inputs.jsonl")

    # Swift normally hardcodes Qwen's full-size vocabulary IDs. Only substitute
    # the fixture's two media IDs and route HTTP in process, without a port.
    with patch.multiple(Qwen3VLTemplate, image_token_id=3, video_token_id=4):
        with TestClient(server.create_app()) as client:
            verifier = client.app.state.verifier.model
            assert not verifier.training and not any(p.requires_grad for p in verifier.parameters())

            def post(session, url, json, **kwargs):
                return client.post(url, json=json)

            with patch("requests.Session.post", autospec=True, side_effect=post) as calls:
                rlhf_main(cpu_args(path))
            assert calls.call_count == 8, "Every rollout must reach the verifier"

        records = [json.loads(line) for line in (path / "trace/trace.jsonl").read_text().splitlines()]
        assert len(records) == 8 and {r["completion"] for r in records} == set(BOXES)
        assert all(not r["error"] and len(r["pred_bboxes_1000"]) == 1 for r in records)
        rewards = [r["final_reward"] for r in records]
        assert min(rewards) < 0 < max(rewards), rewards

        adapter = last_adapter(path / "train")
        assert adapter.name == "checkpoint-2"
        command = merge_command(policy, adapter, merged)
        args = command[command.index("export") + 1:]
        args[args.index("--torch_dtype") + 1] = "float32"
        export_main(args)
        check_merged(merged)
        before = load_file(policy / "model.safetensors")
        after = load_file(merged / "model.safetensors")
        assert before.keys() == after.keys() and any(".visual." in key for key in before)
        changed = [key for key in before if not torch.equal(before[key], after[key])]
        assert changed and all(".language_model." in key for key in changed), changed

        predictor = PolicyInferencer(str(merged), "qwen3_vl", 1, 0)
        prediction = predictor.infer(str(image), "Find a building")
        assert prediction in BOXES, prediction
        print(f"CPU smoke passed: 2 GRPO steps, {len(changed)} updated tensors, merged output {prediction}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This smoke test requires Python assertions. Run without -O.")
    with TemporaryDirectory(prefix="remotezero-") as tmp:
        root = Path(tmp).resolve()
        # Set before importing Torch, Transformers, datasets or Swift.
        os.environ.update(
            CUDA_VISIBLE_DEVICES="", ACCELERATE_USE_CPU="true", OMP_NUM_THREADS="1",
            HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
            MODELSCOPE_CACHE=str(root / "modelscope"), HF_HOME=str(root / "hf"), MPLCONFIGDIR=str(root / "mpl"),
            MODEL_PATH=str(root / "policy"), MAX_PIXELS="802816", IMAGE_MAX_TOKEN_NUM="784",
            REMOTEZERO_VERIFIER_URL="http://testserver/verify", REMOTEZERO_TRACE_ENABLE="1",
            REMOTEZERO_TRACE_DIR=str(root / "trace"), REMOTEZERO_TRACE_SAMPLE_RATE="1", REMOTEZERO_TRACE_MAX_RECORDS="0",
            REMOTEZERO_AREA_WEIGHT="0.5", REMOTEZERO_AREA_THRESHOLD="0.2", REMOTEZERO_CROP_EXPAND_RATIO="0.15",
        )
        with patch("torch.backends.mps.is_available", return_value=False):
            run(root)
