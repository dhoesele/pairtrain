import tempfile
import unittest
from pathlib import Path

from pairtrain.prepare import _split
from pairtrain.settings import PRESETS, TIERS, overrides, resolve
from pairtrain.training import eole_config


class SettingsTests(unittest.TestCase):
    def test_selected_presets_and_training_schedule(self):
        sizes = {
            "tiny": (4, 4, 4096),
            "small": (6, 6, 8192),
            "normal": (8, 6, 12288),
            "large": (12, 8, 16384),
        }
        self.assertEqual(set(PRESETS), set(sizes))
        for name, expected in sizes.items():
            with self.subTest(preset=name):
                plan = resolve("auto", 5000, {}, preset=name, valid=True)
                self.assertEqual(plan["preset"], name)
                m, t = plan["model"], plan["training"]
                self.assertEqual(
                    (m["encoder_layers"], m["decoder_layers"], t["vocab_size"]),
                    expected,
                )
                plan.update(pieces=100, counts={"train": 5000, "valid": 60})
                backend = eole_config(plan, Path("scratch"), "cuda")["training"]
                self.assertEqual(backend["gpu_ranks"], [0])
                self.assertEqual(
                    backend["early_stopping"], 5 if name in {"tiny", "small"} else 0
                )
                self.assertEqual(backend["early_stopping_criteria"], ["ppl"])
                self.assertGreaterEqual(backend["train_steps"], 500)
                if backend["early_stopping"]:
                    self.assertLess(backend["valid_steps"] * 5, backend["train_steps"])
                self.assertEqual(
                    resolve("auto", 5000, {}, preset=name, valid=False)["training"][
                        "early_stopping"
                    ],
                    0,
                )

    def test_step_budget_and_custom_preset(self):
        plan = resolve("auto", 9_000, {}, tokens=2_048_000)
        self.assertEqual(plan["training"]["max_steps"], 12_000)
        self.assertEqual(resolve("auto", 500_000, {})["training"]["max_steps"], 30_000)
        huge = resolve("auto", 400_000_000, {})["training"]
        self.assertGreaterEqual(
            huge["max_steps"] * huge["batch_tokens"] * huge["accumulation"],
            400_000_000 * 24,
        )
        custom = resolve(
            "custom",
            2000,
            {"training": {"early_stopping": 0, "max_steps": 27}},
            preset="small",
        )
        self.assertEqual(custom["model"]["encoder_layers"], 6)
        self.assertEqual(custom["training"]["early_stopping"], 0)
        self.assertEqual(custom["training"]["max_steps"], 27)
        for length in (2, 5001):
            with self.assertRaisesRegex(ValueError, "max_length"):
                resolve(
                    "custom",
                    50,
                    {"training": {"max_length": length, "batch_tokens": 8192}},
                )

    def test_boundaries(self):
        for i, (start, enc, dec, width, heads) in enumerate(TIERS):
            plan = resolve("auto", max(1, start), {})
            model = plan["model"]
            self.assertEqual(
                (
                    model["encoder_layers"],
                    model["decoder_layers"],
                    model["hidden_size"],
                    model["heads"],
                ),
                (enc, dec, width, heads),
            )
            if start:
                lower = resolve("auto", start - 1, {})
                self.assertEqual(lower["model"]["encoder_layers"], TIERS[i - 1][1])
        self.assertEqual(resolve("auto", 400_000_000, {})["model"]["decoder_layers"], 8)

    def test_partial_overrides_and_eole_mapping(self):
        plan = resolve("custom", 400_000, {"model": {"decoder_layers": 1}})
        plan.update(pieces=42, counts={"train": 400_000})
        config = eole_config(plan, Path("scratch"), "cpu")
        self.assertEqual(config["model"]["encoder"]["layers"], 4)
        self.assertEqual(config["model"]["decoder"]["layers"], 1)
        self.assertEqual(config["training"]["gpu_ranks"], [])
        self.assertEqual(config["transforms"], [])
        with self.assertRaises(ValueError):
            resolve("custom", 100, {"model": {"heads": 7}})

    def test_toml_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            for bad in [
                "[model]\nhead=1",
                "[model]\nheads=true",
                "[export]\nprecision='broken'",
                "[training]\nlearning_rate=nan",
                "[training]\nmax_steps=-2",
                "[training]\nearly_stopping=-1",
                "[training]\nearly_stopping=true",
            ]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    overrides(path)
        settings = overrides(Path(__file__).parents[1] / "examples/custom.toml")
        self.assertEqual(settings["export"]["precision"], "int8")

    def test_stable_splits(self):
        self.assertEqual(_split("hi", "ja", 16), "train")
        splits = {_split(str(i), "ja", 5000) for i in range(5000)}
        self.assertEqual(splits, {"train", "valid", "test"})
        for i in range(500):
            self.assertEqual(_split("e\u0301", str(i), 5000), _split("é", str(i), 5000))
