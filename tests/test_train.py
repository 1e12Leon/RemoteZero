"""CPU-only checks for the published configuration and the round transitions."""

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts import train
from scripts.data import load_json_rows, prepare_queries


def option(command, name):
    return command[command.index("--" + name) + 1]


class PaperTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "training examples.jsonl"
        self.output = self.root / "run"
        self.image = self.root / "a.png"
        Image.new("RGB", (64, 64), "white").save(self.image)
        self.row = {
            "images": [self.image.name],
            "messages": [{"role": "user", "content": "<image>Find a helipad"},
                         {"role": "assistant", "content": "old answer"}],
            "solution": "private annotation", "bbox": [0, 0, 100, 100],
        }
        self.source.write_text(json.dumps(self.row))
        self.flags = ["--dataset", str(self.source), "--output-dir", str(self.output),
                      "--policy-devices", "0,1,2,3,4,5,6,7", "--external-verifier", "teacher"]

    def test_annotations_never_enter_policy_inputs(self):
        dest = self.root / "clean.jsonl"
        self.assertEqual(prepare_queries(self.source, dest), 1)
        self.assertEqual(json.loads(dest.read_text()), {
            "images": [str(self.image.resolve())], "raw_image": str(self.image.resolve()),
            "messages": self.row["messages"][:1],
        })
        self.source.write_text("null")
        with self.assertRaises(ValueError):
            load_json_rows(self.source)

    def test_paper_defaults(self):
        cmd = train.training_command(train.BASE_MODEL, self.source, self.output, 8)
        for key, value in {
            "model": "Qwen/Qwen3-VL-8B-Instruct", "rlhf_type": "grpo", "loss_type": "grpo",
            "reward_funcs": "self_verify_reward", "tuner_type": "lora", "deepspeed": "zero2",
            "num_train_epochs": "10", "learning_rate": "5e-6", "torch_dtype": "bfloat16",
            "per_device_train_batch_size": "6", "gradient_accumulation_steps": "8",
            "num_generations": "4", "temperature": "0.9", "freeze_vit": "true",
        }.items():
            self.assertEqual(option(cmd, key), value)
        self.assertEqual(int(option(cmd, "max_length")) + int(option(cmd, "max_completion_length")), 2048)
        self.assertTrue(Path(option(cmd, "system")).read_text().strip())
        self.assertTrue(cmd[cmd.index("--reward_funcs") + 2].startswith("--"))
        for workers in [1, 2, 3, 8]:
            cmd = train.training_command(train.BASE_MODEL, self.source, self.output, workers)
            self.assertEqual((6 * workers * int(option(cmd, "steps_per_generation"))) % 4, 0)

    def test_dry_run_without_data_or_writes(self):
        output = io.StringIO()
        with patch.object(train.subprocess, "Popen") as process, redirect_stdout(output):
            train.run(train.parse_args(self.flags + ["--dry-run", "--dataset", "missing.jsonl"]))
        self.assertEqual(output.getvalue().count("frozen verifier"), 7)
        self.assertFalse(self.output.exists())
        process.assert_not_called()

    def test_seed_and_six_rounds_with_numeric_checkpoint_selection(self):
        self.source.write_text((json.dumps(self.row) + "\n") * 12)
        def fake_swift(cmd, *, env, check):
            self.assertTrue(check)
            self.assertEqual(env["MAX_PIXELS"], "802816")
            self.assertEqual(env["IMAGE_MAX_TOKEN_NUM"], "784")
            self.assertEqual(env["NPROC_PER_NODE"], "8")
            path = Path(option(cmd, "output_dir"))
            if "rlhf" in cmd:
                for step in [9, 10]:
                    adapter = path / f"checkpoint-{step}"
                    adapter.mkdir(parents=True)
                    (adapter / "adapter_config.json").touch()
                    (adapter / "adapter_model.safetensors").touch()
            else:
                self.assertIn("export", cmd)
                self.assertEqual(option(cmd, "adapters"), str(path.parent / "train/checkpoint-10"))
                path.mkdir()
                (path / "model.safetensors").touch()
                (path / "config.json").touch()

        args = train.parse_args(self.flags)
        with patch.object(train, "frozen_verifier") as frozen, redirect_stdout(io.StringIO()), \
                patch.object(train.subprocess, "run", side_effect=fake_swift) as swift:
            train.run(args)
            self.assertEqual(frozen.call_count, 7)
            self.assertEqual(swift.call_count, 14)
            for index in range(7):
                previous = str(self.output.resolve() / f"round-{index - 1}/merged")
                self.assertEqual(frozen.call_args_list[index].args[0], previous if index else "teacher")
                for call in swift.call_args_list[2 * index:2 * index + 2]:
                    self.assertEqual(option(call.args[0], "model"), previous if index else train.BASE_MODEL)
            with self.assertRaises(FileExistsError):
                train.run(args)

    def test_resume_requires_previous_merged_policy(self):
        with self.assertRaises(FileNotFoundError):
            train.run(train.parse_args(self.flags + ["--start-round", "2"]))

    @patch("scripts.train.socket.socket")
    @patch("scripts.train.subprocess.Popen")
    @patch("scripts.train.urlopen")
    def test_verifier_identity_and_shutdown(self, get, start, socket):
        args = train.parse_args(self.flags + ["--verifier-devices", "6,7"])
        process = start.return_value
        process.poll.return_value = None
        health = get.return_value.__enter__
        health.return_value = io.BytesIO(b'{"ready":true,"model_path":"stale"}')
        with self.assertRaisesRegex(RuntimeError, "Unexpected verifier"):
            with train.frozen_verifier("seed", args):
                self.fail("Training should not start with stale weights")
        process.terminate.assert_called_once()
        process.wait.assert_called_once()
        process.reset_mock()
        health.return_value = io.BytesIO(b'{"ready":true,"model_path":"seed"}')
        with train.frozen_verifier("seed", args):
            process.terminate.assert_not_called()
            self.assertEqual(start.call_args.kwargs["env"]["MODEL_PATH"], "seed")
            self.assertEqual(start.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "6,7")
        process.terminate.assert_called_once()
        process.wait.assert_called_once()

    def test_failure_stops_before_export(self):
        self.source.write_text((json.dumps(self.row) + "\n") * 12)
        with patch.object(train, "frozen_verifier") as frozen, redirect_stdout(io.StringIO()), \
                patch.object(train.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "rlhf")) as swift:
            with self.assertRaises(subprocess.CalledProcessError):
                train.run(train.parse_args(self.flags))
            frozen.return_value.__exit__.assert_called_once()
            swift.assert_called_once()

    def test_small_dataset_stops_before_startup(self):
        with self.assertRaisesRegex(ValueError, "at least 12"):
            train.run(train.parse_args(self.flags))
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
