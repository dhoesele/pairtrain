"""Run ordered validation, optionally writing paired files or a training spool."""

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent import futures
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .data import (
    DATA_ERRORS,
    Corpus,
    Filters,
    Report,
    SourceReport,
    _process_pool,
    scan_sources,
)


def _consume(corpora, filters, report, *, out_dir=None, aligned=None, **options):
    pool = getattr(futures, "InterpreterPoolExecutor", _process_pool)
    with ExitStack() as stack:
        temp_dir = aligned.parent if aligned else out_dir
        if aligned:
            spool = stack.enter_context(aligned.open("x", encoding="utf-8"))
        elif out_dir:
            corpus = corpora[0]
            src = stack.enter_context(
                (out_dir / f"train.{corpus.src}").open("x", encoding="utf-8")
            )
            tgt = stack.enter_context(
                (out_dir / f"train.{corpus.tgt}").open("x", encoding="utf-8")
            )
        for index, row, a, b in scan_sources(
            corpora,
            filters,
            report,
            temp_dir=temp_dir,
            executor=pool,
            progress=True,
            **options,
        ):
            if aligned:
                spool.write(f"{index}\t{row}\t{a}\t{b}\n")
            elif out_dir:
                src.write(a + "\n")
                tgt.write(b + "\n")


def process_corpus(corpora, filters, report, *, threads=1, **options):
    if isinstance(corpora, Corpus):
        corpora = (corpora,)
    if threads == 1:
        return _consume(corpora, filters, report, **options)

    # Isolate subinterpreters because they change PyGILState_Check for the
    # life of the process and can break PyTorch autograd.
    job = {
        "corpora": [asdict(c) for c in corpora],
        "filters": asdict(filters),
        "threads": threads,
        "options": options,
    }
    worker = subprocess.run(
        [sys.executable, "-m", "pairtrain.cleaning"],
        input=json.dumps(job, default=os.fspath),
        encoding="utf-8",
        stdout=subprocess.PIPE,
        check=False,
    )
    if worker.returncode:
        raise RuntimeError(
            f"Cleaning worker terminated with status {worker.returncode}."
        )
    result = json.loads(worker.stdout)
    state = result["report"]
    state["reasons"] = Counter(state["reasons"])
    for source in state["sources"]:
        source["reasons"] = Counter(source["reasons"])
        source["splits"] = Counter(source["splits"])
    state["sources"] = [SourceReport(**s) for s in state["sources"]]
    vars(report).update(state)
    if result["error"] is not None:
        raise ValueError(result["error"])


def process_validation(corpora, filters, report, *, threads, aligned=None, clean=None):
    """Audit the entire external holdout with its own row numbers and duplicate index."""
    if not corpora:
        return
    report.validation = Report()
    try:
        process_corpus(
            corpora, filters, report.validation, threads=threads, aligned=aligned
        )
    except DATA_ERRORS as exc:
        raise ValueError(f"External validation data: {exc}") from exc
    if (
        clean is None
    ):  # check reports empty inputs and rejected rows via its exit status
        return
    if not report.validation.kept:
        raise ValueError("No usable external validation pairs.")
    if report.validation.reasons and not clean:
        raise ValueError(
            "Unsafe rows in external validation data. Fix them or use --clean."
        )


def _worker():
    job = json.load(sys.stdin)
    corpora = []
    for fields in job["corpora"]:
        fields["paths"] = tuple(map(Path, fields["paths"]))
        fields["members"] = tuple(fields["members"])
        corpora.append(Corpus(**fields))
    options = job["options"]
    for key in ("out_dir", "aligned"):
        if options.get(key):
            options[key] = Path(options[key])
    report = Report()
    error = None
    try:
        _consume(
            corpora,
            Filters(**job["filters"]),
            report,
            threads=job["threads"],
            **options,
        )
    except DATA_ERRORS as exc:
        # Send partial counters and line numbers back even on a fatal error.
        error = str(exc) or type(exc).__name__
    json.dump({"report": report, "error": error}, sys.stdout, default=vars)


if __name__ == "__main__":
    _worker()
