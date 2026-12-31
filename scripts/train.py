"""Run the external seed and self-evolution rounds of RemoteZero on one host."""

import argparse
import json
import math
import os
import shlex
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data import prepare_queries

BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
SWIFT = [sys.executable, "-m", "swift.cli.main"]
BATCH_PER_DEVICE = 6
GENERATIONS = 4


def rollout_steps(workers):
    """Smallest rollout that contains complete groups of four completions."""
    return GENERATIONS // math.gcd(workers * BATCH_PER_DEVICE, GENERATIONS)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Training JSON or JSONL")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/remotezero"))
    p.add_argument("--model", default=BASE_MODEL, help="Initial policy for round 0")
    p.add_argument("--external-verifier", default=BASE_MODEL, help="Frozen verifier for round 0")
    p.add_argument("--start-round", type=int, default=0, help="Resume after a completed merge")
    p.add_argument("--last-round", type=int, default=6, help="Inclusive, 0 runs only external initialization")
    p.add_argument("--policy-devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"))
    p.add_argument("--verifier-devices", help="Default is the first policy GPU. May be a separate GPU list.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--startup-timeout", type=int, default=1800, help="Verifier startup timeout in seconds")
    p.add_argument("--dry-run", action="store_true", help="Show the plan without loading data, models or GPUs")
    args = p.parse_args(argv)
    if not 0 <= args.start_round <= args.last_round:
        p.error("Require 0 <= start-round <= last-round")
    if not 1 <= args.port <= 65535 or args.startup_timeout <= 0:
        p.error("Invalid port or timeout")
    args.verifier_devices = args.verifier_devices or args.policy_devices.split(",")[0]
    for devices in (args.policy_devices, args.verifier_devices):
        ids = devices.split(",")
        if any(not item or item != item.strip() for item in ids) or len(set(ids)) != len(ids):
            p.error("Expected comma-separated, distinct device IDs")
    args.output_dir = args.output_dir.resolve()
    return args


def training_command(model, dataset, output, workers):
    # ms-swift uses max_length for the prompt in GRPO. Reserve 512
    # completion tokens within the 2048-token budget of Sec. 4.1.
    return SWIFT + [
        "rlhf", "--rlhf_type", "grpo", "--loss_type", "grpo",
        "--model", str(model), "--model_type", "qwen3_vl", "--use_hf", "true",
        "--load_args", "false", "--system", str(ROOT / "prompt.txt"),
        "--external_plugins", str(ROOT / "custom" / "custom_plugin.py"),
        "--reward_funcs", "self_verify_reward",
        "--dataset", str(dataset), "--split_dataset_ratio", "0", "--strict", "true",
        "--tuner_type", "lora", "--lora_rank", "8", "--lora_alpha", "16",
        "--target_modules", "all-linear", "--freeze_vit", "true", "--freeze_aligner", "true",
        "--torch_dtype", "bfloat16", "--bf16", "true", "--deepspeed", "zero2",
        "--gradient_checkpointing", "true", "--attn_impl", "sdpa",
        "--per_device_train_batch_size", str(BATCH_PER_DEVICE), "--gradient_accumulation_steps", "8",
        "--num_train_epochs", "10", "--learning_rate", "5e-6",
        "--max_length", "1536", "--max_completion_length", "512",
        "--truncation_strategy", "delete", "--use_vllm", "false",
        "--num_generations", str(GENERATIONS), "--temperature", "0.9",
        "--steps_per_generation", str(rollout_steps(workers)),
        "--eval_strategy", "no", "--save_strategy", "epoch", "--save_total_limit", "1",
        "--logging_steps", "1", "--report_to", "none",
        "--output_dir", str(output), "--add_version", "false",
    ]


def merge_command(model, adapter, destination):
    return SWIFT + [
        "export", "--model", str(model), "--model_type", "qwen3_vl", "--use_hf", "true",
        "--adapters", str(adapter), "--merge_lora", "true",
        "--torch_dtype", "bfloat16", "--output_dir", str(destination),
    ]


def last_adapter(directory):
    checkpoints = [path for path in directory.glob("checkpoint-*")
                   if path.name.removeprefix("checkpoint-").isdigit() and path.is_dir()]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint in {directory}")
    latest = max(checkpoints, key=lambda path: int(path.name.split("-")[-1]))
    if not (latest / "adapter_config.json").is_file() or not any(latest.glob("adapter_model.*")):
        raise FileNotFoundError(f"Incomplete LoRA checkpoint: {latest}")
    return latest


def check_merged(directory):
    if not (directory / "config.json").is_file() or not any(directory.glob("model*.safetensors")):
        raise FileNotFoundError(f"Expected a merged policy in {directory}")


@contextmanager
def frozen_verifier(model, args):
    # Refuse to accidentally score this round with an earlier service.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.verifier_devices,
               MODEL_PATH=model, REMOTEZERO_PORT=str(args.port))
    process = subprocess.Popen([sys.executable, str(ROOT / "server.py")], env=env)
    try:
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Verifier exited during startup (code {process.returncode})")
            try:
                with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                    status = json.load(response)
            except (URLError, TimeoutError):
                time.sleep(1)
                continue
            if status.get("model_path") != model or status.get("ready") is not True:
                raise RuntimeError(f"Unexpected verifier: {status}")
            yield
            return
        raise TimeoutError("Timed out waiting for the verifier")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def run(args):
    workers = len(args.policy_devices.split(","))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.policy_devices, MAX_PIXELS="802816",
               IMAGE_MAX_TOKEN_NUM="784", NPROC_PER_NODE=str(workers),
               REMOTEZERO_VERIFIER_URL=f"http://127.0.0.1:{args.port}/verify")
    rounds = range(args.start_round, args.last_round + 1)
    inputs = args.output_dir / f"round-{args.start_round}" / "queries.jsonl"
    if not args.dry_run:
        for index in rounds:
            path = args.output_dir / f"round-{index}"
            if path.exists():
                raise FileExistsError(f"Will not overwrite {path}. Choose a fresh output or --start-round.")
        if args.start_round:
            check_merged(args.output_dir / f"round-{args.start_round - 1}" / "merged")
        # TRL's RepeatSampler drops incomplete rollout batches.
        batch = workers * BATCH_PER_DEVICE * rollout_steps(workers) // GENERATIONS
        count = prepare_queries(args.dataset.resolve(), inputs, min_count=batch)
        print(f"Prepared {count} image-query pairs in {inputs}", flush=True)
        if count % batch:
            print(f"Sampler drops the last {count % batch} queries after shuffling each epoch.", flush=True)

    for index in rounds:
        directory = args.output_dir / f"round-{index}"
        merged = directory / "merged"
        policy = str(args.output_dir / f"round-{index-1}" / "merged") if index else args.model
        verifier = policy if index else args.external_verifier
        train = training_command(policy, inputs, directory / "train", workers)
        print(f"Round {index} | policy {policy} | frozen verifier {verifier}", flush=True)
        if args.dry_run:
            print(f"  verifier GPU(s) {args.verifier_devices} | policy GPU(s) {args.policy_devices}"
                  f" | input {args.dataset} | MAX_PIXELS={env['MAX_PIXELS']}")
            print(" ", shlex.join(train))
            print(" ", shlex.join(merge_command(policy, directory / "train/checkpoint-<last>", merged)))
            continue
        with frozen_verifier(verifier, args):
            subprocess.run(train, env=env, check=True)
        adapter = last_adapter(directory / "train")
        subprocess.run(merge_command(policy, adapter, merged), env=env, check=True)
        check_merged(merged)
        print(f"Saved round {index} policy to {merged}", flush=True)


if __name__ == "__main__":
    run(parse_args())
