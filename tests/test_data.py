import gzip
import io
import json
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from pairtrain.cli import main
from pairtrain.data import BATCH_ROWS, MAX_BYTES, Corpus, Filters, Report, scan
from pairtrain.prepare import _sample, _token_batches, tokenize


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src, self.tgt = self.root / "train.en", self.root / "train.de"
        self.out = self.root / "result"

    def call(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        memory = {
            "total_bytes": 8 << 30,
            "available_bytes": 6 << 30,
            "usable_bytes": 6 << 30,
        }
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch("pairtrain.cli.system_info", return_value={"ram": memory}),
        ):
            code = main(list(map(str, args)))
        self.assertEqual(code, status, (out.getvalue(), err.getvalue()))
        return json.loads(out.getvalue()) if code != 2 else err.getvalue()

    def aligned(self, a, b):
        self.src.write_text(a, encoding="utf-8")
        self.tgt.write_text(b, encoding="utf-8")

    def test_strict_utf8_and_alignment(self):
        self.src.write_bytes(b"\xef\xbb\xbfone\r\nbad\xff\nthree\nfour\nfive")
        self.tgt.write_bytes(b"eins\nzwei\ndrei\0\nvier\nfuenf\n")
        original = self.src.read_bytes()
        result = self.call("clean", self.src, self.tgt, "--out", self.out)
        self.assertEqual(self.src.read_bytes(), original)
        self.assertEqual(
            result["report"]["reasons"], {"invalid_utf8": 1, "unsafe_character": 1}
        )
        self.assertEqual(result["report"]["examples"][1]["detail"], "U+0000")
        self.assertEqual((self.out / "train.en").read_text(), "one\nfour\nfive\n")
        self.assertEqual((self.out / "train.de").read_text(), "eins\nvier\nfuenf\n")
        self.assertIn(
            "already exists",
            self.call("clean", self.src, self.tgt, "--out", self.out, status=2),
        )

    def test_final_unpaired_line_is_fatal(self):
        self.aligned("a\nb\nc", "a\nb")
        error = self.call("clean", self.src, self.tgt, "--out", self.out, status=2)
        self.assertIn("row 3", error)
        self.assertFalse(self.out.exists())

    def test_length_percentage_symmetric_inclusive_and_nfc(self):
        self.aligned(
            "1234567890\n1234567\n1234567890\n123456\ne\u0301 a",
            "1234567\n1234567890\n123456\n1234567890\néa",
        )
        result = self.call(
            "check", self.src, self.tgt, "--max-length-diff-pct", 30, status=1
        )
        self.assertEqual([x["row"] for x in result["report"]["examples"]], [3, 4])

    def test_character_exceptions_do_not_bypass_required_checks(self):
        self.aligned(
            "a\nb\nक्‍ष\n中文\nعَرَبِيّ\n€50\n<unk>\n\U0001ffff\n",
            "😃\n\ufffd\nख\n中文\nلغة\n€50\nWort\nlast\n",
        )
        result = self.call(
            "check",
            self.src,
            self.tgt,
            "--characters",
            "normal",
            "--allow-tgt",
            "😃",
            status=1,
        )
        self.assertEqual(
            result["report"]["reasons"],
            {"character_filter": 1, "reserved_token": 1, "unsafe_character": 1},
        )
        self.assertEqual(result["report"]["kept"], 5)

    def test_compressed_tsv_and_disk_deduplication(self):
        path = self.root / "data.tsv.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write("Hi  all\tHallo\nHi all\tHallo\nx\ty\tz\nok\tja\n")
        result = self.call(
            "clean",
            "--pairs",
            path,
            "--from",
            "en",
            "--to",
            "de",
            "--normalize-whitespace",
            "--deduplicate",
            "--out",
            self.out,
        )
        self.assertEqual(
            result["report"]["reasons"], {"tsv_columns": 1, "duplicate": 1}
        )
        self.assertEqual((self.out / "train.en").read_text(), "Hi all\nok\n")

    def test_overlong_line_drained(self):
        self.aligned("a" * (MAX_BYTES * 3) + "\nyes", "no\nja")
        result = self.call("clean", self.src, self.tgt, "--out", self.out)
        self.assertEqual(result["report"]["reasons"], {"line_too_long": 1})
        self.assertEqual((self.out / "train.de").read_text(), "ja\n")

    def test_parallel_clean_agrees_with_serial_across_rows_and_bytes(self):
        pairs = [(f"a {i}".encode(), f"b {i}".encode()) for i in range(BATCH_ROWS * 2)]
        pairs[0] = (b"\xef\xbb\xbf a  0 ", b"b 0")
        pairs[BATCH_ROWS - 1] = (b"bad\xff", b"good")
        pairs[BATCH_ROWS] = (b"good", b"bad\0")
        pairs[BATCH_ROWS + 1] = (b"a 0", b"b 0")
        pairs.extend(
            [(bytes([i]) * MAX_BYTES, bytes([i]) * MAX_BYTES) for i in range(65, 77)]
        )
        pairs.extend(
            [
                (b"x" * (3 * MAX_BYTES), b"too long"),
                ("a🙂".encode(), b"emoji"),
                (b"a", b"very long"),
                ("e\u0301 a".encode(), "éa".encode()),
            ]
        )
        for side, path in enumerate((self.src, self.tgt)):
            path.write_bytes(b"\r\n".join(pair[side] for pair in pairs))
        flags = [
            "--characters",
            "normal",
            "--max-length-diff-pct",
            40,
            "--normalize-whitespace",
            "--deduplicate",
        ]
        serial = self.root / "serial"
        self.call("clean", self.src, self.tgt, "--out", serial, "--threads", 1, *flags)
        report = self.call(
            "clean", self.src, self.tgt, "--out", self.out, "--threads", 3, *flags
        )["report"]
        for name in ("train.en", "train.de", "report.json"):
            self.assertEqual(
                (serial / name).read_bytes(), (self.out / name).read_bytes()
            )
        self.assertEqual(
            report["reasons"],
            {
                "invalid_utf8": 1,
                "unsafe_character": 1,
                "duplicate": 1,
                "line_too_long": 1,
                "character_filter": 1,
                "length_difference": 1,
            },
        )
        self.assertEqual(
            [x["row"] for x in report["examples"]],
            [
                BATCH_ROWS,
                BATCH_ROWS + 1,
                BATCH_ROWS + 2,
                len(pairs) - 3,
                len(pairs) - 2,
                len(pairs) - 1,
            ],
        )
        self.assertEqual((self.out / "train.de").read_text().splitlines()[-1], "éa")

    def test_max_rows_counts_raw_pairs_and_does_not_read_an_unmatched_tail(self):
        self.aligned("\0\na\nb\nc\n", "a\nb\nc\n")
        commands = [
            ("check",),
            ("clean", "--out", self.out),
            ("train", "--clean", "--plan-only"),
        ]
        for action, *options in commands:
            with self.subTest(action=action):
                result = self.call(
                    action,
                    self.src,
                    self.tgt,
                    "--max-rows",
                    3,
                    "--threads",
                    2,
                    *options,
                    status=int(action == "check"),
                )
                report = result["report"]
                self.assertEqual(
                    (report["rows"], report["kept"], report["limited"]), (3, 2, True)
                )
                self.assertEqual(report["reasons"], {"unsafe_character": 1})
        self.assertEqual((self.out / "train.en").read_text(), "a\nb\n")
        error = self.call("check", self.src, self.tgt, "--max-rows", 4, status=2)
        self.assertIn("Unmatched row 4", error)
        for flag, value in (("--max-rows", 0), ("--threads", -1)):
            self.assertIn(
                "positive",
                self.call("check", self.src, self.tgt, flag, value, status=2),
            )

    def test_fatal_alignment_error_discards_staged_batches_and_retains_report(self):
        count = BATCH_ROWS * 3
        self.aligned("\0\n" + "ok\n" * count, "ja\n" * count)
        error = self.call(
            "clean", self.src, self.tgt, "--out", self.out, "--threads", 2, status=2
        )
        self.assertIn(f"Unmatched row {count + 1}", error)
        self.assertIn('"unsafe_character": 1', error)
        self.assertEqual(set(self.root.iterdir()), {self.src, self.tgt})

    def test_demo_respects_both_limits_after_rejections_and_deduplication(self):
        lines = ["", "0"] + [str(i) for i in range(2048)]
        self.aligned("\n".join(lines + ["unmatched"]), "\n".join(lines))
        args = [
            "train",
            self.src,
            self.tgt,
            "--clean",
            "--mode",
            "demo",
            "--deduplicate",
            "--threads",
            3,
            "--plan-only",
        ]
        report = self.call(*args)["report"]
        self.assertEqual(
            (report["kept"], report["rows"], report["limited"]), (2048, 2050, True)
        )
        self.aligned("ok\n" * 10_001, "ja\n" * 10_000)
        report = self.call(*args)["report"]
        self.assertEqual(
            (report["kept"], report["rows"], report["limited"]), (1, 10_000, True)
        )

    def test_multicore_process_fallback_preserves_order(self):
        self.aligned("x\n" * BATCH_ROWS + "\0\nz", "a\n" * BATCH_ROWS + "b\nc")
        report = Report()
        rows = list(
            scan(Corpus.resolve([self.src, self.tgt]), Filters(), report, threads=2)
        )
        self.assertEqual(len(rows), BATCH_ROWS + 1)
        self.assertEqual(rows[-1], (BATCH_ROWS + 2, "z", "c"))
        self.assertEqual(report.reasons, {"unsafe_character": 1})

    def test_prefetch_stops_at_the_byte_or_pair_limit(self):
        self.aligned("a", "b")
        for line_length, max_read in ((1, 4), (32, 1)):
            read = []

            def source(*args, read=read, line_length=line_length, **kwargs):
                for i in range(1000):
                    read.append(i)
                    yield b"x" * line_length

            with (
                patch("pairtrain.data._lines", source),
                patch("pairtrain.data.BATCH_ROWS", 4),
                patch("pairtrain.data.BATCH_BYTES", 64),
            ):
                rows = scan(
                    Corpus.resolve([self.src, self.tgt]),
                    Filters(),
                    Report(),
                    threads=2,
                    executor=ThreadPoolExecutor,
                )
                try:
                    self.assertEqual(next(rows)[0], 1)
                    # Two inputs, two workers, two queued batches per worker.
                    self.assertLessEqual(len(read), 2 * 2 * 2 * max_read)
                finally:
                    rows.close()

    def test_empty_normalization_reserved_markers_and_bounded_examples(self):
        self.aligned(
            "first\n" + "\u200b\n" * 10000 + "＜ｕｎｋ＞!\nlast\n",
            "erste\n" + "wort\n" * 10001 + "letzte\n",
        )
        report = self.call("clean", self.src, self.tgt, "--out", self.out)["report"]
        self.assertEqual(
            report["reasons"], {"empty_after_normalization": 10000, "reserved_token": 1}
        )
        self.assertEqual(len(report["examples"]), 12)
        self.assertEqual(report["examples"][0]["file"], str(self.src))
        self.assertEqual((self.out / "train.de").read_text(), "erste\nletzte\n")
        self.assertNotIn("wort", json.dumps(report))

    def test_utf16_bom_cannot_hide_behind_invalid_first_source_row(self):
        self.src.write_bytes(b"\x00\nsecond\n")
        self.tgt.write_bytes(b"\xff\xfe\nzweite\n")
        self.assertIn(
            "UTF-16",
            self.call("clean", self.src, self.tgt, "--out", self.out, status=2),
        )
        self.assertFalse(self.out.exists())
        tsv = self.root / "wrong.tsv"
        tsv.write_bytes(b"ok\t\xff\xfe\n")
        error = self.call(
            "check", "--pairs", tsv, "--from", "en", "--to", "de", status=2
        )
        self.assertIn(f"{tsv} target: expected UTF-8", error)

    def test_tokenizer_sample_shrinks_for_long_rows_but_reaches_the_tail(self):
        records = [("train", i, str(i), "x" * 1000) for i in range(1000)]
        records += [("valid", i, "holdout", "z") for i in range(150)]
        with patch("pairtrain.prepare.SAMPLE_BYTES", 10_000):
            sample = _sample(records, 17)
            self.assertEqual(sample, _sample(records, 17))
        self.assertLessEqual(len(sample), 10)
        self.assertGreater(max(int(a) for a, _ in sample), 500)

    def test_native_token_batches_are_bounded_by_count_and_characters(self):
        records = [("train", i, "a" * n, "b") for i, n in enumerate((1, 1, 1, 8, 2))]
        with (
            patch("pairtrain.prepare.TOKEN_BATCH_PAIRS", 2),
            patch("pairtrain.prepare.TOKEN_BATCH_CHARS", 10),
        ):
            batches = list(_token_batches(records))
        self.assertEqual(list(map(len, batches)), [2, 1, 1, 1])
        self.assertEqual([row for batch in batches for row in batch], records)

    def test_native_batch_error_is_retried_per_sentence_with_original_row_numbers(self):
        def encode(text, **kwargs):
            if isinstance(text, list) or text == "bad":
                raise RuntimeError("unencodable")
            return [1 if text == "first" else 2]

        pool = Mock()
        pool.num_threads.return_value = 3
        tokenizer = Mock()
        tokenizer.encode.side_effect = encode
        tokenizer.get_piece_size.return_value = 3
        tokenizer.unk_id.return_value = 0
        tokenizer.id_to_piece.side_effect = ["<unk>", "left", "right"].__getitem__
        tokenizer.is_control.return_value = False
        records = [
            ("train", 4, "first", "other"),
            ("train", 19, "other", "bad"),
            ("train", 21, "bad", "first"),
            ("train", 30, "other", "first"),
        ]
        report = Report(rows=4, kept=4)
        stats = tokenize(records, tokenizer, self.root, report, 10, pool)
        self.assertEqual(tokenizer.encode.call_args_list[0].kwargs["num_threads"], 3)
        self.assertIs(tokenizer.encode.call_args_list[0].kwargs["thread_pool"], pool)
        self.assertEqual(stats["train"], 2)
        self.assertEqual(report.kept, 2)
        self.assertEqual(report.reasons, {"tokenization": 2})
        self.assertEqual(
            [(e["row"], e["side"]) for e in report.examples],
            [(19, "target"), (21, "source")],
        )
        self.assertEqual((self.root / "train.src").read_text(), "left\nright\n")
        self.assertEqual((self.root / "train.tgt").read_text(), "right\nleft\n")

    def test_zip_direction_and_ambiguous_pairs(self):
        path = self.root / "example.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("README", "Extra file")
            z.writestr("dir/example.de-en.de", "eins\nzwei")
            z.writestr("dir/example.de-en.en", "one\ntwo")
        result = self.call(
            "clean", path, "--from", "en", "--to", "de", "--out", self.out
        )
        self.assertEqual(result["report"]["kept"], 2)
        self.assertEqual((self.out / "train.en").read_text(), "one\ntwo\n")
        self.assertEqual((self.out / "train.de").read_text(), "eins\nzwei\n")
        self.assertFalse((self.root / "dir").exists())
        with zipfile.ZipFile(path, "a") as z:
            z.writestr("other.en", "three")
            z.writestr("other.de", "drei")
        self.assertIn(
            "one matching",
            self.call("check", path, "--from", "en", "--to", "de", status=2),
        )

    def test_late_error_and_demo_bound(self):
        self.aligned("ok\n" * 25000 + "\0", "ja\n" * 25001)
        error = self.call("train", self.src, self.tgt, "--plan-only", status=2)
        self.assertIn("25001", error)
        demo = self.call("train", self.src, self.tgt, "--mode", "demo", "--plan-only")
        self.assertEqual(demo["plan"]["pairs"], 2048)
        self.assertTrue(demo["report"]["limited"])
        full = self.call("train", self.src, self.tgt, "--clean", "--plan-only")
        self.assertEqual(full["plan"]["pairs"], 25000)

    def test_no_accidental_filter_or_language_guess(self):
        self.aligned("ok", "ja")
        self.assertIn(
            "--clean",
            self.call(
                "train",
                self.src,
                self.tgt,
                "--max-length-diff-pct",
                10,
                "--plan-only",
                status=2,
            ),
        )
        self.assertIn("distinct", self.call("check", self.src, self.src, status=2))
        self.assertIn(
            "between",
            self.call(
                "check", self.src, self.tgt, "--max-length-diff-pct", "nan", status=2
            ),
        )
