"""One local training direction, multiple input formats and relative source weights."""

import gzip
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pairtrain.cli import main
from pairtrain.settings import overrides

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DIRECTION = '[data]\nfrom = "en"\nto = "de"\n'
ALIGNED = '[[sources]]\nsource = "tiny.en"\ntarget = "tiny.de"\n'
TSV = '[[sources]]\npairs = "extra.tsv"\n'


class SourcesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "train.toml"
        for name in ("tiny.en", "tiny.de", "extra.tsv"):
            (self.root / name).write_bytes((EXAMPLES / name).read_bytes())

    def call(self, action, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        ram = {
            "total_bytes": 8 << 30,
            "available_bytes": 6 << 30,
            "usable_bytes": 6 << 30,
        }
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch("pairtrain.cli.system_info", return_value={"ram": ram}),
        ):
            code = main([action, "--config", str(self.config), *map(str, args)])
        self.assertEqual(code, status, (out.getvalue(), err.getvalue()))
        return err.getvalue() if code == 2 else json.loads(out.getvalue())

    def test_example_config_and_implicit_custom_mode(self):
        self.config.write_bytes((EXAMPLES / "weighted.toml").read_bytes())
        result = self.call("train", "--plan-only", "--threads", 1)
        self.assertEqual(result["direction"], ["en", "de"])
        self.assertEqual(
            result["inputs"],
            [str(self.root / f) for f in ("tiny.en", "tiny.de", "extra.tsv")],
        )
        self.assertEqual(result["report"]["kept"], 24)
        plan = result["plan"]
        self.assertEqual((plan["mode"], plan["pairs"]), ("auto", 24))
        self.assertEqual(
            [(s["pairs"], s["weight"], s["share"]) for s in plan["sources"]],
            [(16, 1, 0.25), (8, 3, 0.75)],
        )
        self.assertEqual(self.call("check")["report"], result["report"])
        self.assertEqual(
            self.call("train", "--plan-only", "--mode", "demo")["plan"]["preset"],
            "demo",
        )

        with self.config.open("a", encoding="utf-8") as f:
            f.write('\n[training]\nmax_steps = 123\n[export]\nprecision = "int8"\n')
        custom = self.call("train", "--plan-only")["plan"]
        self.assertEqual(custom["mode"], "custom")
        self.assertEqual(custom["training"]["max_steps"], 123)
        self.assertEqual(custom["export"]["precision"], "int8")
        self.assertIn(
            "custom", self.call("train", "--mode", "demo", "--plan-only", status=2)
        )

    def test_mixed_formats_shared_deduplication_and_order(self):
        # All three documents have a fresh first row, including their own BOM.
        self.config.write_text(
            DIRECTION + ALIGNED + '[[sources]]\npairs = "mix.tsv.gz"\nweight = 5\n'
            '[[sources]]\nzip = "archive.zip"\n'
        )
        with gzip.open(self.root / "mix.tsv.gz", "wb") as stream:
            stream.write(
                b"\xef\xbb\xbfThe   key is blue.\tDer Schl\xc3\xbcssel ist blau.\n"
                b"wrong columns\nThe sky is blue.\tDer Himmel ist blau.\nbad\tbad\xff\n"
            )
        with zipfile.ZipFile(self.root / "archive.zip", "w") as archive:
            archive.writestr(
                "dir/mix.de", "Der Himmel ist blau.\nGras ist grün.\ninvalid\x00\n"
            )
            archive.writestr(
                "dir/mix.en", "\ufeffThe sky is blue.\nGrass is green.\nlast\n"
            )
        originals = {p: p.read_bytes() for p in self.root.iterdir()}
        flags = ["--normalize-whitespace", "--deduplicate"]
        serial, parallel = self.root / "serial", self.root / "parallel"
        one = self.call("clean", "--out", serial, "--threads", 1, *flags)
        many = self.call("clean", "--out", parallel, "--threads", 3, *flags)
        self.assertEqual(one, many)
        self.assertEqual(self.call("check", *flags, status=1), one)
        report = many["report"]
        self.assertEqual((report["rows"], report["kept"]), (23, 18))
        self.assertEqual(
            report["reasons"],
            {
                "duplicate": 2,
                "tsv_columns": 1,
                "invalid_utf8": 1,
                "unsafe_character": 1,
            },
        )
        self.assertEqual(
            [(s["rows"], s["kept"]) for s in report["sources"]],
            [(16, 16), (4, 1), (3, 1)],
        )
        self.assertEqual(
            [(e["source_index"], e["row"]) for e in report["examples"]],
            [(2, 1), (2, 2), (2, 4), (3, 1), (3, 3)],
        )
        self.assertEqual(report["examples"][2]["file"], str(self.root / "mix.tsv.gz"))
        self.assertEqual(
            report["examples"][-1]["file"], f"{self.root}/archive.zip!dir/mix.de"
        )
        self.assertEqual(json.loads((parallel / "report.json").read_text()), report)
        for lang, tail in (
            ("en", "The sky is blue.\nGrass is green.\n"),
            ("de", "Der Himmel ist blau.\nGras ist grün.\n"),
        ):
            expected = (self.root / f"tiny.{lang}").read_text(encoding="utf-8") + tail
            for folder in (serial, parallel):
                self.assertEqual(
                    (folder / f"train.{lang}").read_text(encoding="utf-8"), expected
                )
        for path, data in originals.items():
            self.assertEqual(path.read_bytes(), data)
        self.assertIn("Unsafe rows", self.call("train", "--plan-only", status=2))
        planned = self.call("train", "--plan-only", "--clean", *flags)
        self.assertEqual(planned["report"], report)
        self.assertEqual([s["weight"] for s in planned["plan"]["sources"]], [1, 5, 1])

    def test_alignment_failure_discards_all_output_and_limits_are_global(self):
        self.config.write_text(DIRECTION + TSV + ALIGNED + TSV)
        (self.root / "tiny.de").write_text("eins\nzwei\n")
        out = self.root / "out"
        for threads in (1, 2):
            err = self.call("clean", "--out", out, "--threads", threads, status=2)
            self.assertIn("sources[2]", err)
            self.assertIn("tiny.de", err)
            self.assertIn("Unmatched row 3", err)
            self.assertFalse(out.exists())
        capped = self.call("train", "--max-rows", 10, "--plan-only")
        self.assertTrue(capped["report"]["limited"])
        self.assertEqual([r["rows"] for r in capped["report"]["sources"]], [8, 2, 0])
        self.assertEqual(
            [s["share"] for s in capped["plan"]["sources"]], [0.5, 0.5, 0.0]
        )

    def test_many_sources_global_limits_and_empty_sources(self):
        self.config.write_text(ALIGNED * 130)
        demo = self.call("train", "--plan-only", "--mode", "demo", "--threads", 2)
        self.assertEqual(demo["report"]["kept"], 2048)
        self.assertTrue(demo["report"]["limited"])
        self.assertEqual(demo["report"]["sources"][-1]["rows"], 0)
        clean = self.call(
            "train", "--plan-only", "--clean", "--deduplicate", "--threads", 1
        )
        self.assertEqual(clean["report"]["kept"], 16)
        self.assertEqual(clean["report"]["reasons"], {"duplicate": 16 * 129})
        self.assertEqual(len(clean["report"]["examples"]), 12)
        self.assertEqual(
            [s["share"] for s in clean["plan"]["sources"]], [1.0] + [0.0] * 129
        )

    def test_direction_resolution_and_competing_inputs(self):
        self.config.write_text(ALIGNED)
        self.assertEqual(self.call("check")["direction"], ["en", "de"])
        self.config.write_text(
            ALIGNED + '[[sources]]\nsource = "tiny.de"\ntarget = "tiny.en"\n'
        )
        self.assertIn("same language direction", self.call("check", status=2))
        self.config.write_text(TSV)
        self.assertIn("distinct language", self.call("check", status=2))
        self.assertEqual(
            self.call("check", "--from", "en", "--to", "de")["report"]["rows"], 8
        )
        self.config.write_text(DIRECTION + TSV)
        for args in (
            ("--from", "de"),
            ("--to", "fr"),
            ("--pairs", "other.tsv"),
            ("a.en", "a.de"),
            ("--pairs", "a.tsv", "--pairs", "b.tsv"),
        ):
            with self.subTest(args=args):
                self.call("check", *args, status=2)
        self.config.write_text(
            DIRECTION + ALIGNED + '[[sources]]\npairs = "missing.tsv"\n'
        )
        self.assertIn("sources[2]", self.call("train", "--plan-only", status=2))

    def test_invalid_source_settings(self):
        bad = [
            "sources = []",
            'sources = ["a.tsv"]',
            '[sources]\npairs = "a.tsv"',
            '[[sources]]\nsource = "a.en"',
            TSV + 'target = "b.de"',
            TSV + 'zip = "b.zip"',
            TSV + "wieght = 2",
            '[[sources]]\nzip = "bad.gz"',
            '[[sources]]\npairs = ""',
            '[[sources]]\npairs = "https://example.org/a.tsv"',
            "[[sources]]\npairs = 3",
            '[data]\nfrom = "en"',
            '[data]\nfrom = "en"\nto = "EN"',
            DIRECTION + 'file = "x"',
        ]
        bad.extend(
            TSV + "weight = " + w
            for w in ("0", "-1", "true", "1.5", '"2"', "inf", "nan")
        )
        for content in bad:
            with self.subTest(config=content):
                self.config.write_text(content)
                with self.assertRaises(ValueError):
                    overrides(self.config)
