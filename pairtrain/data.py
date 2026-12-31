"""Bounded, line-aligned processing for parallel text and two-column TSV."""

from __future__ import annotations

import bz2
import gzip
import lzma
import multiprocessing
import os
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata as ud
import zipfile
import zlib
from collections import Counter, deque
from concurrent import futures
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice, zip_longest
from pathlib import Path

MAX_BYTES = 65536
BATCH_ROWS = 4096
BATCH_BYTES = 1024 * 1024
DEMO_PAIRS = 2048
DEMO_ROWS = 10_000
DATA_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    EOFError,
    sqlite3.Error,
    zipfile.BadZipFile,
    lzma.LZMAError,
    zlib.error,
)
COMPRESSION = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}
LANG = re.compile(r"[a-zA-Z]{2,3}(?:[-_][a-zA-Z0-9]{2,8})*")
UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ufdd0-\ufdef\ufffe\uffff]")
PLANE_END = re.compile(
    "["
    + "".join(
        chr(plane * 65536 + offset)
        for plane in range(1, 17)
        for offset in (65534, 65535)
    )
    + "]"
)
RESERVED = re.compile(r"<blank>|</?s>|<unk>|｟newline｠|⦅newline⦆")
OTHER_BOMS = (b"\xff\xfe", b"\xfe\xff", b"\0\0\xfe\xff")
# SentencePiece's nmt_nfkc can turn lines made only of these characters into empty text.
EMPTY_AFTER_NORMALIZATION = re.compile(
    r"[\s\u061c\u200b\u200c\u200e\u200f▁\ufeff\ufffd]+"
)


def language(path):
    if path.suffix in COMPRESSION:
        path = path.with_suffix("")
    return path.suffix[1:]


def training_name(index):
    """Keep the original train.src/train.tgt filenames for the first input."""
    return "train" if index == 0 else f"train_{index + 1}"


@dataclass(frozen=True)
class Corpus:
    paths: tuple[Path, ...]
    src: str
    tgt: str
    members: tuple[str, ...] = ()
    weight: int = 1

    @property
    def files(self):
        names = (
            [f"{self.paths[0]}!{m}" for m in self.members]
            if self.members
            else list(map(str, self.paths))
        )
        files = {"source": names[0], "target": names[-1]}
        if len(names) == 1:
            files["pair"] = names[0]
        return files

    @classmethod
    def resolve(cls, files, pairs=None, src=None, tgt=None, *, weight=1):
        archive = len(files) == 1 and files[0].suffix.lower() == ".zip" and not pairs
        if pairs and not files:
            paths = (pairs,)
        elif archive:
            paths = tuple(files)
        elif not pairs and len(files) == 2:
            paths = tuple(files)
            src, tgt = src or language(paths[0]), tgt or language(paths[1])
        else:
            raise ValueError(
                "Provide two files, one bilingual ZIP, --pairs PATH for two-column TSV, "
                "or --config PATH with [[sources]]."
            )
        if (
            not all(LANG.fullmatch(x or "") for x in (src, tgt))
            or src.lower() == tgt.lower()
        ):
            raise ValueError("Specify distinct language codes, e.g. --from en --to de.")
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Missing file: {path}")
        if archive:
            # Require an explicit direction. Archive order is often alphabetical.
            with zipfile.ZipFile(paths[0]) as z:
                names = Counter(z.namelist())
            matches = []
            for name in names:
                prefix, _, suffix = name.rpartition(".")
                other = f"{prefix}.{tgt}"
                if prefix and suffix == src and names[other]:
                    if names[other] > 1 or names[name] > 1:
                        raise ValueError("ZIP contains duplicate language entries.")
                    matches.append((name, other))
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one matching .{src} and .{tgt} file pair in ZIP."
                )
            return cls(paths, src, tgt, matches[0], weight)
        return cls(paths, src, tgt, weight=weight)


@dataclass(frozen=True)
class Filters:
    normal: bool = False
    difference: float | None = None
    allow_src: str = ""
    allow_tgt: str = ""
    normalize: bool = False
    deduplicate: bool = False


@dataclass
class SourceReport:
    files: dict
    weight: int
    rows: int = 0
    kept: int = 0
    reasons: Counter = field(default_factory=Counter)
    splits: Counter = field(default_factory=Counter)

    def summary(self, index):
        result = {
            "index": index,
            "files": self.files,
            "weight": self.weight,
            "rows": self.rows,
            "kept": self.kept,
            "rejected": self.rows - self.kept,
            "reasons": dict(self.reasons),
        }
        if self.splits:
            result["splits"] = dict(self.splits)
        return result


@dataclass
class Report:
    rows: int = 0
    kept: int = 0
    reasons: Counter = field(default_factory=Counter)
    examples: list = field(default_factory=list)
    limited: bool = False
    sources: list[SourceReport] = field(default_factory=list)
    validation: Report | None = None

    def reject(self, row, reason, side="pair", detail="", *, source_index=0):
        self.reasons[reason] += 1
        source = self.sources[source_index] if self.sources else None
        if source:
            source.reasons[reason] += 1
        if len(self.examples) < 12:
            example = {"row": row, "side": side, "reason": reason, "detail": detail}
            if source:
                example["source_index"] = source_index + 1
                if side in source.files:
                    example["file"] = source.files[side]
            self.examples.append(example)

    def summary(self):
        result = {
            "rows": self.rows,
            "kept": self.kept,
            "rejected": self.rows - self.kept,
            "reasons": dict(self.reasons),
            "examples": self.examples,
            "limited": self.limited,
            "sources": [s.summary(i) for i, s in enumerate(self.sources, 1)],
        }
        if self.validation is not None:
            result["validation"] = self.validation.summary()
        return result

    def training_sources(self, *, tokenized):
        counts = [s.splits["train"] if tokenized else s.kept for s in self.sources]
        total = sum(s.weight for s, count in zip(self.sources, counts) if count)
        return [
            {
                "index": i + 1,
                "name": training_name(i),
                "pairs": counts[i],
                "weight": s.weight,
                "share": s.weight / total if counts[i] else 0.0,
            }
            for i, s in enumerate(self.sources)
        ]


def _lines(stream, name, *, tsv=False):
    """Bound allocation even if a damaged input contains a massive line."""
    first = True
    while raw := stream.readline(MAX_BYTES + 2):
        if first:
            if raw.startswith(OTHER_BOMS):
                raise ValueError(f"{name}: expected UTF-8, found UTF-16/32 BOM")
            if (
                tsv
                and raw.count(b"\t") == 1
                and raw.partition(b"\t")[2].startswith(OTHER_BOMS)
            ):
                raise ValueError(f"{name} target: expected UTF-8, found UTF-16/32 BOM")
            first = False
        data = (
            raw.removesuffix(b"\n").removesuffix(b"\r") if raw.endswith(b"\n") else raw
        )
        if len(data) > MAX_BYTES:
            while raw and not raw.endswith(b"\n"):
                raw = stream.readline(MAX_BYTES)
            yield None
        else:
            yield data


@lru_cache(maxsize=4096)
def normal_char(c):
    category = ud.category(c)
    return (
        category[0] in "LMNP" or category in {"Zs", "Sc", "Sm"} or c in "\u200c\u200d"
    )


# Skip per-character Python calls for allowed Latin-1 characters.
UNUSUAL = re.compile(
    "[^" + re.escape("".join(chr(i) for i in range(256) if normal_char(chr(i)))) + "]"
)


def _decode(raw, row, side, filters):
    offset = 3 if row == 1 and raw.startswith(b"\xef\xbb\xbf") else 0
    try:
        text = raw[offset:].decode("utf-8")
    except UnicodeDecodeError as error:
        return "invalid_utf8", side, f"byte offset {offset + error.start}"
    unsafe = UNSAFE.search(text)
    bad = unsafe[0] if unsafe else None
    if not bad and not text.isascii():
        match = PLANE_END.search(text)
        bad = match[0] if match else None
    if bad:
        return "unsafe_character", side, f"U+{ord(bad):04X}"
    if not text.strip():
        return "empty", side, ""
    has_marker = (
        "<" in text or "｟" in text or "＜" in text or "﹤" in text or "⦅" in text
    )
    if has_marker and RESERVED.search(ud.normalize("NFKC", text)):
        return "reserved_token", side, ""
    if filters.normal:
        allowed = filters.allow_src if side == "source" else filters.allow_tgt
        bad = next(
            (
                m[0]
                for m in UNUSUAL.finditer(text)
                if m[0] not in allowed and not normal_char(m[0])
            ),
            None,
        )
        if bad:
            return "character_filter", side, f"U+{ord(bad):04X}"
    if not text.isascii() and EMPTY_AFTER_NORMALIZATION.fullmatch(text):
        return "empty_after_normalization", side, f"U+{ord(text.strip()[0]):04X}"
    return " ".join(text.split()) if filters.normalize else text


def _length(text, normalized):
    text = ud.normalize("NFC", text)
    if normalized or text.isascii():
        return len(text) - text.count(" ")
    return sum(map(len, text.split()))


def _validate(raw, row, filters):
    """Return a pair, a rejection (reason, side, detail), or an alignment error."""
    if not raw:
        return ()
    if None in raw:
        side = "pair" if len(raw) == 1 else ("source" if raw[0] is None else "target")
        return "line_too_long", side, ""
    if len(raw) == 1:
        raw = raw[0].split(b"\t", 2)
        if len(raw) != 2:
            return "tsv_columns", "pair", ""
    a = _decode(raw[0], row, "source", filters)
    if not isinstance(a, str):
        return a
    b = _decode(raw[1], row, "target", filters)
    if not isinstance(b, str):
        return b
    if filters.difference is not None:
        s, t = _length(a, filters.normalize), _length(b, filters.normalize)
        if 100 * abs(s - t) > filters.difference * max(s, t):
            return "length_difference", "pair", f"{s} vs {t}"
    return a, b


def _batches(rows, missing, batch_rows):
    """Bound both very long pairs and very large numbers of short pairs."""
    batch = []
    size = 0
    for raw in rows:
        if missing in raw:
            batch.append(())
            break
        batch.append(raw)
        size += len(raw[0] or b"")
        if len(raw) == 2:
            size += len(raw[1] or b"")
        if size >= BATCH_BYTES or len(batch) >= batch_rows:
            yield batch
            batch = []
            size = 0
    if batch:
        yield batch


def _validate_batch(batch, filters, start):
    return [_validate(raw, i, filters) for i, raw in enumerate(batch, start)]


def _process_pool(max_workers):
    # Avoid forking an initialized training runtime or needing a forkserver socket.
    return futures.ProcessPoolExecutor(
        max_workers, mp_context=multiprocessing.get_context("spawn")
    )


def _validated(rows, missing, filters, threads, workers, demo, report):
    if threads == 1:
        for i, raw in enumerate(rows, 1):
            yield _validate(() if missing in raw else raw, i, filters)
        return
    pending = deque()
    start = 1
    while True:
        # Never prefetch more rows than the demo could still accept.
        first = start
        window = islice(rows, DEMO_PAIRS - report.kept) if demo else rows
        for batch in _batches(window, missing, 256 if demo else BATCH_ROWS):
            pending.append(workers.submit(_validate_batch, batch, filters, start))
            start += len(batch)
            if len(pending) >= 2 * threads:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()
        if not demo or start == first or report.kept >= DEMO_PAIRS:
            return


def _streams(corpus, stack):
    if corpus.members:
        for member in corpus.members:
            # Separate handles avoid repeatedly seeking between multi-GB entries.
            z = stack.enter_context(zipfile.ZipFile(corpus.paths[0]))
            yield _lines(stack.enter_context(z.open(member)), member)
    else:
        for path in corpus.paths:
            stream = stack.enter_context(COMPRESSION.get(path.suffix, open)(path, "rb"))
            yield _lines(stream, path, tsv=len(corpus.paths) == 1)


def _source_rows(corpora, filters, report, threads, workers, demo, max_rows):
    """Restart line numbering and alignment checks at every input boundary."""
    missing = object()
    for index, corpus in enumerate(corpora):
        try:
            with ExitStack() as inputs:
                rows = zip_longest(*_streams(corpus, inputs), fillvalue=missing)
                if max_rows:
                    rows = islice(rows, max_rows - report.rows)
                validated = _validated(
                    rows, missing, filters, threads, workers, demo, report
                )
                inputs.callback(validated.close)
                for row, result in enumerate(validated, 1):
                    report.rows += 1
                    report.sources[index].rows = row
                    if not result:
                        raise ValueError(
                            f"Unmatched row {row}: input files have different line counts."
                        )
                    yield index, row, result
        except DATA_ERRORS as exc:
            names = ", ".join(map(str, corpus.paths))
            raise ValueError(f"sources[{index + 1}] ({names}): {exc}") from exc


def scan_sources(
    corpora,
    filters,
    report,
    *,
    demo=False,
    temp_dir=None,
    threads=1,
    max_rows=None,
    progress=False,
    executor=_process_pool,
):
    """Scan in declaration order. Only the worker pool, limits and duplicate index span sources."""
    if threads < 1 or (max_rows is not None and max_rows < 1):
        raise ValueError("--threads and --max-rows must be positive.")
    threads = min(threads, getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    if demo:
        max_rows = min(max_rows or DEMO_ROWS, DEMO_ROWS)
    report.sources = [SourceReport(c.files, c.weight) for c in corpora]
    with ExitStack() as stack:
        workers = (
            stack.enter_context(executor(max_workers=threads)) if threads > 1 else None
        )
        if filters.deduplicate:
            temp = stack.enter_context(tempfile.TemporaryDirectory(dir=temp_dir))
            seen = sqlite3.connect(Path(temp) / "pairs.db")
            stack.callback(seen.close)
            seen.execute("PRAGMA journal_mode=OFF")
            seen.execute(
                "CREATE TABLE pairs (a TEXT, b TEXT, PRIMARY KEY(a,b)) WITHOUT ROWID"
            )

        start = last = time.monotonic()
        records = _source_rows(
            corpora, filters, report, threads, workers, demo, max_rows
        )
        stack.callback(records.close)
        for index, row, result in records:
            if len(result) == 3:
                report.reject(row, *result, source_index=index)
            elif (
                filters.deduplicate
                and not seen.execute(
                    "INSERT OR IGNORE INTO pairs VALUES (?,?)", result
                ).rowcount
            ):
                report.reject(row, "duplicate", source_index=index)
            else:
                report.kept += 1
                report.sources[index].kept += 1
                yield index, row, *result
            if report.rows == max_rows or (demo and report.kept >= DEMO_PAIRS):
                report.limited = True
                return
            if progress and report.rows % 65536 == 0:
                now = time.monotonic()
                if now - last >= 30:
                    rate = report.rows / (now - start)
                    print(
                        f"Checked {report.rows:,} pairs, kept {report.kept:,} ({rate:,.0f} rows/s)",
                        file=sys.stderr,
                        flush=True,
                    )
                    last = now


def scan(corpus, filters, report, **options):
    """Yield (original row number, source, target) for one corpus."""
    for _, row, a, b in scan_sources((corpus,), filters, report, **options):
        yield row, a, b
