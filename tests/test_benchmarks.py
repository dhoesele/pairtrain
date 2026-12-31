"""Plan, data isolation, sampling and checkpoint policy without the training extra."""

import io
import json
import math
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pairtrain.checkpoints import (
    PAYLOAD,
    WEIGHTS,
    candidates,
    for_export,
    preserve,
    read,
    save,
    steps,
)
from pairtrain.cli import main
from pairtrain.memory import check_memory
from pairtrain.prepare import _sample
from pairtrain.sampling import UnigramSampler
from pairtrain.settings import overrides, resolve
from pairtrain.training import eole_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RAM = {"total_bytes": 32 << 30, "available_bytes": 24 << 30, "usable_bytes": 24 << 30}
MACHINE = {
    "ram": RAM,
    "gpus": [
        {
            "name": "GPU",
            "cuda_index": 0,
            "free_bytes": 12 << 30,
            "total_bytes": 16 << 30,
        }
    ],
}


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "train.toml"
        for name in ("tiny.en", "tiny.de", "extra.tsv"):
            (self.root / name).write_bytes((EXAMPLES / name).read_bytes())
        self.inputs = [self.root / "tiny.en", self.root / "tiny.de"]

    def call(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch("pairtrain.cli.system_info", return_value=MACHINE),
            patch("pairtrain.cli.inventory", return_value=MACHINE),
        ):
            actual = main([*map(str, args), "--threads", "1"])
        self.assertEqual(actual, status, err.getvalue())
        return err.getvalue() if actual == 2 else json.loads(out.getvalue())

    def test_defaults_and_cuda_noam_mapping(self):
        for mode in ("demo", "auto", "custom"):
            plan = resolve(mode, 100, {})
            plan.update(pieces=42, counts={"train": 100})
            training = eole_config(plan, self.root, "cpu")["training"]
            self.assertEqual(training["keep_checkpoint"], 10)
            self.assertEqual(training["compute_dtype"], "fp32")
            self.assertFalse(training["use_amp"])
            self.assertEqual(training["decay_method"], "none")
            self.assertEqual(plan["training"]["average_checkpoints"], 1)
            self.assertEqual(
                plan["sentencepiece"],
                {
                    "sample_pairs": 100000,
                    "sample_bytes": 32 << 20,
                    "split_digits": False,
                    "nbest_size": 0,
                },
            )

        self.config.write_text("""[training]
schedule = "noam"
warmup_steps = 123
mixed_precision = true
keep_checkpoints = 7
average_checkpoints = 3
validation_interval = 15
[sentencepiece]
sample_pairs = 200
sample_bytes = 8388608
split_digits = true
nbest_size = 8
alpha = 0.3
[export]
precision = "int8"
""")
        args = ["train", *self.inputs, "--plan-only", "--config", self.config]
        self.assertIn("--device cuda", self.call(*args, status=2))
        for flag, dtype in (([], "fp16"), (["--mixed-precision", "bf16"], "bf16")):
            plan = self.call(*args, "--device", "cuda", *flag)["plan"]
            self.assertEqual(plan["export"]["precision"], "int8")
            self.assertEqual(plan["sentencepiece"]["sample_pairs"], 200)
            self.assertEqual(plan["sentencepiece"]["alpha"], 0.3)
            self.assertEqual(plan["training"]["learning_rate"], 1.0)
            self.assertEqual(
                plan["memory"]["VRAM"]["components_bytes"]["autocast weight cache"],
                plan["parameters"] * 2,
            )
            plan.update(pieces=42, counts={"train": 16})
            backend = eole_config(plan, self.root, "cuda")["training"]
            self.assertEqual(backend["compute_dtype"], dtype)
            self.assertTrue(backend["use_amp"])
            self.assertEqual(backend["decay_method"], "noam")
            self.assertEqual(backend["warmup_steps"], 123)
            self.assertEqual(backend["save_checkpoint_steps"], 15)
            self.assertEqual(backend["keep_checkpoint"], 7)
            if dtype == "fp16":
                with self.assertRaisesRegex(ValueError, "cuda"):
                    eole_config(plan, self.root, "cpu")
                with self.assertRaisesRegex(ValueError, "cuda"):
                    check_memory(plan, MACHINE, "cpu")
            else:
                self.assertEqual(
                    eole_config(plan, self.root, "cpu")["training"]["compute_dtype"],
                    "bf16",
                )
                check_memory(plan, MACHINE, "cpu")
        self.assertEqual(
            resolve("custom", 5, {"training": {"schedule": "noam"}})["training"][
                "warmup_steps"
            ],
            4000,
        )

    def test_invalid_training_and_validation_settings(self):
        for section, cases in {
            "training": [
                'schedule = "cosine"',
                'schedule = "noam"\nwarmup_steps = 0',
                "warmup_steps = 200",
                "mixed_precision = 1",
                'mixed_precision = "int8"',
                "keep_checkpoints = false",
                "average_checkpoints = 0",
                "keep_checkpoints = -1",
                'checkpoint_selection = "bogus"',
            ],
            "sentencepiece": [
                "split_digits = 0",
                'split_digits = "yes"',
                "sample_pairs = true",
                "sample_bytes = 0",
                "sample_pairs = -10",
                "alpha = nan",
                "alpha = 0",
                "nbest_size = 0\nalpha = 0.5",
                "nbest_size = 1",
                "nbest_size = 513",
                "nbest_size = -5",
                "nbest_size = true",
                "alpha = inf",
            ],
            "validation": [
                'source = "tiny.en"',
                'pairs = "extra.tsv"\nweight = 2',
                'pairs = "extra.tsv"\nzip = "valid.zip"',
                'pairs = "https://example.org/dev"',
            ],
        }.items():
            for case in cases:
                with self.subTest(section=section, case=case):
                    self.config.write_text(f"[{section}]\n{case}\n")
                    with self.assertRaises(ValueError):
                        overrides(self.config)
        self.config.write_text(
            "[training]\nkeep_checkpoints = 2\naverage_checkpoints = 3\n"
        )
        msg = self.call(
            "train", *self.inputs, "--plan-only", "--config", self.config, status=2
        )
        self.assertIn("average_checkpoints", msg)

    def test_external_validation_is_separate_and_uncapped(self):
        (self.root / "dirty.tsv").write_bytes(b"one\teins\nbad\xff\twrong\ntwo\tzwei\n")
        with zipfile.ZipFile(self.root / "valid.zip", "w") as archive:
            archive.writestr("a/dev.de", "Hallo\n")
            archive.writestr("a/dev.en", "Hello\n")
        self.config.write_text("""[[validation]]
pairs = "extra.tsv"
[[validation]]
pairs = "dirty.tsv"
[[validation]]
zip = "valid.zip"
""")
        args = [*self.inputs, "--max-rows", "2", "--config", self.config]
        error = self.call("train", *args, "--plan-only", status=2)
        self.assertIn("external validation", error)
        result = self.call("train", *args, "--plan-only", "--clean")
        plan, report = result["plan"], result["report"]
        self.assertEqual(report["kept"], 2)
        self.assertEqual(report["rejected"], 0)
        self.assertTrue(report["limited"])
        valid = report["validation"]
        self.assertFalse(valid["limited"])
        self.assertEqual((valid["rows"], valid["kept"]), (12, 11))
        self.assertEqual(valid["examples"][0]["source_index"], 2)
        self.assertEqual(valid["examples"][0]["row"], 2)
        self.assertEqual(valid["examples"][0]["file"], str(self.root / "dirty.tsv"))
        self.assertEqual((plan["pairs"], len(plan["sources"])), (2, 1))
        self.assertEqual(plan["validation"], valid)
        self.assertEqual(plan["training"]["early_stopping"], 5)
        self.assertIn("validation bucket", plan["memory"]["RAM"]["components_bytes"])
        self.assertEqual(self.call("check", *args, status=1)["report"], report)
        self.assertIn(
            "TOML",
            self.call(
                "train",
                *args,
                "--plan-only",
                "--validation-pairs",
                self.root / "extra.tsv",
                status=2,
            ),
        )

    def test_external_alignment_and_empty_after_clean(self):
        left, right = self.root / "valid.en", self.root / "valid.de"
        left.write_text("hi\nthere\n")
        right.write_text("hallo\n")
        args = [
            "train",
            *self.inputs,
            "--validation",
            left,
            right,
            "--clean",
            "--max-rows",
            "1",
            "--plan-only",
        ]
        self.assertIn("Unmatched row 2", self.call(*args, status=2))
        left.write_text("\n")
        self.assertIn("No usable external validation", self.call(*args, status=2))
        left.write_text("hi\n")
        planned = self.call(*args)
        self.assertEqual(planned["plan"]["validation"]["kept"], 1)
        self.assertEqual(planned["plan"]["pairs"], 1)

    def test_sample_caps_and_split_exclusion(self):
        rows = [("train", i, str(i), "y" * 100) for i in range(500)]
        rows += [("valid", i, "never", "holdout") for i in range(500)]
        first = _sample(rows, 71, 8, 32000)
        self.assertEqual(len(first), 8)
        self.assertEqual(first, _sample(rows, 71, 8, 32000))
        self.assertNotEqual(first, _sample(rows, 72, 8, 32000))
        self.assertTrue(any(int(a) > 400 for a, _ in first))
        self.assertLess(len(_sample(rows, 71, 8, 500)), 8)

    def checkpoint(self, step, score):
        folder = self.root / f"step_{step}"
        folder.mkdir()
        for name in PAYLOAD:
            (folder / name).write_text("{}")
        save(
            folder / "config.json",
            {"training": {"compute_dtype": "bf16", "use_amp": True}},
        )
        sizes = {name: (folder / name).stat().st_size for name in PAYLOAD}
        save(
            folder / "progress.json",
            {
                "step": step,
                "validation_perplexity": score,
                "stopped_early": False,
                "fingerprint": "a" * 64,
                "sizes": sizes,
            },
        )
        return folder

    def test_partial_progress_and_damaged_pinned_model_fall_back_to_complete_step(self):
        training = {
            "average_checkpoints": 1,
            "checkpoint_selection": "best",
            "early_stopping": 2,
        }
        first = self.checkpoint(1, 1.5)
        best = self.root / "best"
        preserve(first, best)
        first.rename(self.root / ".rotated")
        self.checkpoint(2, 3.0)
        self.assertEqual(candidates(self.root, training)[0][0], 1)
        (best / WEIGHTS).write_bytes(b"")
        for step, change in enumerate(
            [
                {"sizes": None},
                {"sizes": {}},
                {"validation_perplexity": "bad"},
                {"stopped_early": 1},
                {"fingerprint": None},
            ],
            3,
        ):
            progress = self.checkpoint(step, 1.0) / "progress.json"
            save(progress, {**read(progress), **change})
        with redirect_stderr(io.StringIO()):
            self.assertEqual(list(steps(self.root)), [2])
            self.assertEqual(candidates(self.root, training)[0][0], 2)

    def test_ranking_latest_fallback_and_inference_config(self):
        training = {
            "average_checkpoints": 2,
            "checkpoint_selection": "best",
            "early_stopping": 0,
        }
        for step, score in [(2, 12.3), (10, 4.5), (11, 5.0)]:
            self.checkpoint(step, score)
        (self.root / "step_50").mkdir()
        (self.root / ".checkpoint-temp").mkdir()
        with redirect_stderr(io.StringIO()):
            self.assertEqual(list(steps(self.root)), [2, 10, 11])
            self.assertEqual(
                [s for s, _, _ in candidates(self.root, training)], [10, 11]
            )
            training["checkpoint_selection"] = "last"
            self.assertEqual(
                [s for s, _, _ in candidates(self.root, training)], [11, 10]
            )
            for step in (2, 10, 11):
                progress = self.root / f"step_{step}/progress.json"
                save(progress, {**read(progress), "validation_perplexity": None})
            training.update(checkpoint_selection="best", average_checkpoints=1)
            folder, result = for_export(self.root, {"training": training})
        self.assertEqual(result["selected_step"], 11)
        self.assertNotIn("best_validation_perplexity", result)
        self.assertFalse((folder / "optimizer.pt").exists())
        self.assertFalse(
            json.loads((folder / "config.json").read_text())["training"]["use_amp"]
        )
        self.assertTrue(
            json.loads((self.root / "step_11/config.json").read_text())["training"][
                "use_amp"
            ]
        )


class SamplingTests(unittest.TestCase):
    class Vocab:
        pieces = ("<unk>", "a", "b", "ab")

        def get_score(self, i):
            return 0 if i == 3 else -math.log(2)

        def nbest_encode_as_ids(self, text, nbest_size):
            return [[3], [1, 2]]

        get_piece_size = lambda self: len(self.pieces)
        id_to_piece = lambda self, i: self.pieces[i]
        is_control = lambda self, i: False
        unk_id = lambda self: 0
        normalize = lambda self, text: text

    def test_unigram_mass_and_seed_for_full_and_finite_sampling(self):
        for size in (-1, 2):
            sampler = UnigramSampler(self.Vocab(), 17, size, 1)
            repeat = UnigramSampler(self.Vocab(), 17, size, 1)
            paths = [sampler.encode("ab") for _ in range(2000)]
            self.assertEqual(paths, [repeat.encode("ab") for _ in range(2000)])
            self.assertAlmostEqual(paths.count([3]) / len(paths), 0.8, delta=0.03)
        self.assertEqual(
            UnigramSampler(self.Vocab(), 17, -1, 1).encode("aΩΩb"), [1, 0, 2]
        )
