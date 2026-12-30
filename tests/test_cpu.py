"""CPU training and export tests."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from pairtrain.export import translate

HOME = Path(__file__).resolve().parents[1]
DEPS = all(importlib.util.find_spec(m) for m in ("eole", "torch", "sentencepiece", "ctranslate2"))


@unittest.skipUnless(DEPS, "requires training extras")
class CPUTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run_dir = self.root / "run"

    def train(self, *args, status=0):
        result = subprocess.run(
            [sys.executable, "-m", "pairtrain", "train", *args, "--run", self.run_dir,
             "--device", "cpu", "--threads", "2"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, cwd=HOME, text=True,
            capture_output=True, timeout=180,
        )
        self.assertEqual(result.returncode, status, result.stderr[-2500:])
        if not status:
            return json.loads(result.stdout)
        return result.stderr

    def test_parallel_audit_preserves_autograd_in_host_process(self):
        code = """
import torch
from pairtrain.cli import main
assert main(["check", "examples/tiny.en", "examples/tiny.de", "--threads", "2"]) == 0
x = torch.ones(1, requires_grad=True)
(x * 3).sum().backward()
assert x.grad.item() == 3
"""
        result = subprocess.run([sys.executable, "-"], input=code, cwd=HOME, text=True,
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_demo_archive(self):
        src, tgt = HOME / "examples/tiny.en", HOME / "examples/tiny.de"
        path = self.train(src, tgt, "--mode", "demo")["package"]
        with zipfile.ZipFile(path) as z:
            folder, = {s.split("/")[0] for s in z.namelist()}
            meta = json.loads(z.read(folder + "/metadata.json"))
            self.assertEqual((meta["from_code"], meta["to_code"]), ("en", "de"))
            self.assertIsNone(z.testzip())
            self.assertIn(folder + "/model/model.bin", z.namelist())
            self.assertTrue(all(not s.endswith((".tsv", ".src", ".tgt", ".pt", ".safetensors"))
                                for s in z.namelist()))
        predicted = translate(path, src.read_text(encoding="utf-8").splitlines(), threads=2)
        references = tgt.read_text(encoding="utf-8").splitlines()
        # Memorization is intentional. Catch broken vocabularies and constant output.
        self.assertGreaterEqual(sum(a == b for a, b in zip(predicted, references)), 12)
        if importlib.util.find_spec("argostranslate"):
            self.check_consumer(path, src, predicted)

    def test_weighted_training_samples_after_batching_and_token_errors(self):
        # The first source loses all its rows. The third loses a duplicate
        # and a long target. Both token failures must retain local row numbers.
        bad = self.root / "bad.tsv"
        bad.write_bytes(b"bad\xff\twrong\n" + b"word " * 400 + b"\tgut\n")
        extra = self.root / "extra.tsv"
        extra.write_bytes((HOME / "examples/extra.tsv").read_bytes() +
                          "The key is blue.\tDer Schlüssel ist blau.\n".encode() + b"long\t" + b"wort " * 400)
        config = self.root / "weighted.toml"
        config.write_text(f"""[data]
from = "en"
to = "de"
[[sources]]
pairs = "bad.tsv"
weight = 10
[[sources]]
source = "{HOME / 'examples/tiny.en'}"
target = "{HOME / 'examples/tiny.de'}"
[[sources]]
pairs = "extra.tsv"
weight = 3
""")
        result = self.train("--config", config, "--mode", "demo", "--clean", "--deduplicate")
        report = result["report"]
        self.assertEqual((report["rows"], report["kept"]), (28, 24))
        self.assertEqual([s["kept"] for s in report["sources"]], [0, 16, 8])
        errors = [(r["source_index"], r["row"], r["file"]) for r in report["examples"]
                  if r["reason"] == "token_length"]
        self.assertEqual(errors, [(1, 2, str(bad)), (3, 10, str(extra))])
        plan = json.loads(Path(result["plan"]).read_text())
        self.assertEqual([s["share"] for s in plan["sources"]], [0.0, 0.25, 0.75])
        settings = json.loads((self.run_dir / "eole.json").read_text())
        self.assertEqual({k: v["weight"] for k, v in settings["data"].items()}, {"train_2": 1, "train_3": 3})
        for name, count in (("train_2", 16), ("train_3", 8)):
            for side in ("src", "tgt"):
                lines = Path(settings["data"][name]["path_" + side]).read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), count)
        self.assertTrue(Path(result["package"]).is_file())
        self.assertEqual(json.loads((self.run_dir / "report.json").read_text()), report)

        # Exercise Eole's real iterator. Its within-batch duplicate suppression
        # would reduce the weight of the smaller source with an oversized bucket.
        code = """
import json, sys
from collections import Counter
from itertools import islice
from eole.config.run import TrainConfig
from eole.inputters.dynamic_iterator import build_dynamic_dataset_iter
from eole.inputters.inputter import build_vocab
with open(sys.argv[1]) as f:
    config = TrainConfig(**json.load(f))
config._validate_data_config()
vocabs = build_vocab(config, {"src": [], "tgt": []})
batches = build_dynamic_dataset_iter(config, {}, vocabs)
counts = Counter(name for batch, _ in islice(batches, 40) for name in batch["cid"])
assert counts["train_2"] > 0 and counts["train_3"] == 3 * counts["train_2"], counts
"""
        check = subprocess.run([sys.executable, "-c", code, self.run_dir / "eole.json"],
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "EOLE_TORCH_COMPILE": "0"},
                               text=True, capture_output=True, timeout=60)
        self.assertEqual(check.returncode, 0, check.stderr)

    def check_consumer(self, path, src, predicted):
        # Isolate all package paths and caches from the user's installed models.
        env = dict(os.environ, HOME=str(self.root), ARGOS_PACKAGES_DIR=str(self.root / "packages"),
                   XDG_DATA_HOME=str(self.root / "data"), XDG_CACHE_HOME=str(self.root / "cache"),
                   XDG_CONFIG_HOME=str(self.root / "config"))
        probe = """
import json, sys, zipfile
from pathlib import Path
import ctranslate2
from argostranslate import package, settings

with zipfile.ZipFile(sys.argv[1]) as archive:
    archive.extractall(settings.package_data_dir)
model, = package.get_installed_packages()
assert (model.from_code, model.to_code) == ("en", "de")
sentences = Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()
inputs = [model.tokenizer.encode(line) for line in sentences]
engine = ctranslate2.Translator(str(model.package_path / "model"), device="cpu", intra_threads=2)
output = engine.translate_batch(inputs, beam_size=4, replace_unknowns=True, length_penalty=0.2)
print(json.dumps([model.tokenizer.decode(item.hypotheses[0]).strip() for item in output]))
"""
        result = subprocess.run([sys.executable, "-c", probe, path, src], cwd=HOME, env=env,
                                text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), predicted)

    def test_token_error_before_training(self):
        src, tgt = self.root / "test.en", self.root / "test.de"
        src.write_text("good\n" * 50 + "a " * 400, encoding="utf-8")
        tgt.write_text("gut\n" * 51, encoding="utf-8")
        error = self.train(src, tgt, "--mode", "demo", status=2)
        self.assertIn("token_length", error)
        self.assertIn('"row": 51', error)
        self.assertFalse((self.run_dir / "checkpoints").exists())

    def test_refuse_oversized_model_before_backend(self):
        config = self.root / "impossible.toml"
        config.write_text("[model]\nhidden_size = 32768\n")
        error = self.train(HOME / "examples/tiny.en", HOME / "examples/tiny.de",
                           "--mode", "custom", "--config", config, status=2)
        self.assertIn("Training refused", error)
        self.assertIn("RAM shortfall", error)
        self.assertIn("AdamW", error)
        self.assertFalse((self.run_dir / "checkpoints").exists())
        self.assertFalse((self.run_dir / "eole.json").exists())
        plan = json.loads((self.run_dir / "plan.json").read_text())
        self.assertFalse(plan["memory"]["RAM"]["fits"])
        self.assertIsNone(plan["pairs"])
        self.assertFalse(plan["admitted"])
        self.assertFalse((self.run_dir / "sentencepiece.model").exists())

    def test_best_checkpoint_with_validation(self):
        for language in ("en", "de"):
            lines = (HOME / f"examples/tiny.{language}").read_text(encoding="utf-8").splitlines()
            numbered = "".join(f"{i}. {lines[i % len(lines)]}\n" for i in range(1100))
            (self.root / f"numbered.{language}").write_text(numbered, encoding="utf-8")
        config = self.root / "early.toml"
        config.write_text("""[model]
encoder_layers = 1
decoder_layers = 1
hidden_size = 64
heads = 2
[training]
batch_tokens = 256
learning_rate = 0.003
max_steps = 500
validation_interval = 10
early_stopping = 2
""")
        result = self.train(self.root / "numbered.en", self.root / "numbered.de",
                            "--mode", "custom", "--config", config)
        self.assertTrue(result["stopped_early"])
        self.assertLess(result["steps"], 500)
        self.assertLess(result["selected_step"], result["steps"])
        self.assertGreater(result["best_validation_perplexity"], 0)
        self.assertTrue(Path(result["package"]).is_file())
        self.assertTrue((self.run_dir / "checkpoints/best/model.00.safetensors").is_file())

    def test_config_only_training_keeps_duplicates_in_one_unweighted_split(self):
        examples = (HOME / "examples/extra.tsv").read_text(encoding="utf-8").splitlines()
        pairs = [f"{i} " + examples[i % len(examples)] for i in range(400)]
        (self.root / "sample.tsv").write_text("\n".join(pairs), encoding="utf-8")
        # Neither source alone meets the holdout threshold. The same 400
        # pairs occur in each with different training weights.
        config = self.root / "sources.toml"
        config.write_text("""[data]
from = "en"
to = "de"
[[sources]]
pairs = "sample.tsv"
weight = 2
[[sources]]
pairs = "sample.tsv"
weight = 5
[model]
encoder_layers = 1
decoder_layers = 1
hidden_size = 64
heads = 2
[training]
batch_tokens = 256
learning_rate = 0.003
max_steps = 100
early_stopping = 0
[export]
precision = "float32"
""")
        result = self.train("--config", config, "--clean")
        self.assertEqual(result["steps"], 100)
        first, second = result["report"]["sources"]
        self.assertEqual(first["splits"], second["splits"])
        self.assertEqual(sum(first["splits"].values()), 400)
        plan = json.loads(Path(result["plan"]).read_text())
        self.assertEqual(plan["mode"], "custom")
        data = json.loads((self.run_dir / "eole.json").read_text())["data"]
        self.assertEqual({k: v["weight"] for k, v in data.items()}, {"train": 2, "train_2": 5, "valid": 1})
        for split in ("valid", "test"):
            lines = (self.run_dir / f"{split}.tsv").read_text(encoding="utf-8").splitlines()
            n = first["splits"][split]
            self.assertGreater(n, 0)
            self.assertEqual(plan["counts"][split], 2 * n)
            self.assertEqual(lines[:n], lines[n:])
        self.assertTrue(Path(result["package"]).is_file())

    def test_mixed_data_clean_and_disposable_trial(self):
        src, tgt = self.root / "dirty.en", self.root / "dirty.de"
        src.write_bytes((HOME / "examples/tiny.en").read_bytes().rstrip() +
                        b"\nwrong\xff\ninvalid\nlong\nunmatched tail\n")
        tgt.write_bytes((HOME / "examples/tiny.de").read_bytes().rstrip() +
                        b"\nwrong\nbad\x00\n" + b"word " * 400 + b"\n")
        result = self.train(src, tgt, "--mode", "demo", "--clean", "--max-rows", "19")
        report = result["report"]
        self.assertTrue(report["limited"])
        self.assertEqual(report["rows"], 19)
        self.assertEqual(report["kept"], 16)
        self.assertEqual(report["reasons"], dict(invalid_utf8=1, unsafe_character=1, token_length=1))
        self.assertEqual(report["examples"][-1]["file"], str(tgt))
        self.assertEqual(report["examples"][-1]["row"], 19)
        plan = json.loads(Path(result["plan"]).read_text())
        self.assertTrue(plan["memory"]["RAM"]["fits"])
        self.assertEqual(plan["counts"]["train"], 16)
        self.assertEqual(plan["counts"]["unknown_pieces"], 0)
        self.assertEqual(result["selected_step"], 400)
        self.assertFalse(result["stopped_early"])

        # The trial must work with an empty corpus and leave no checkpoints.
        scratch = self.root / "trial"
        scratch.mkdir()
        for name in ("vocab.txt", "train.src", "train.tgt"):
            (scratch / name).write_bytes((self.run_dir / name).read_bytes() if name == "vocab.txt" else b"")
        code = """
import json, sys, torch
from pathlib import Path
from pairtrain.training import trial, training_log
torch.set_num_threads(2)
plan = json.loads(Path(sys.argv[1]).read_text())
plan['training']['accumulation'] = 2
with training_log():
    trial(plan, Path(sys.argv[2]), 'cpu')
"""
        check = subprocess.run([sys.executable, "-c", code, result["plan"], scratch],
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "EOLE_TORCH_COMPILE": "0"},
                               cwd=HOME, text=True, capture_output=True, timeout=60)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual(sorted(p.name for p in scratch.iterdir()), ["train.src", "train.tgt", "vocab.txt"])

    def test_bad_zip_rejected(self):
        zpath = self.root / "bad.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("translation/../metadata.json", "{}")
        with self.assertRaisesRegex(ValueError, "archive path"):
            translate(zpath, ["test"])
