"""Command-line interface for Pairtrain."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .cleaning import process_corpus, process_validation
from .data import DATA_ERRORS, Corpus, Filters, Report
from .hardware import describe, inventory, system_info, training_gpu
from .memory import check_memory
from .settings import (
    FIELDS,
    PRESETS,
    compute_dtype,
    input_corpora,
    overrides,
    resolve,
    validation_corpora,
)


def parser():
    root = argparse.ArgumentParser(
        prog="pairtrain",
        description="Train a bilingual model and export an Argos Translate package.",
    )
    commands = root.add_subparsers(dest="action", required=True)
    commands.add_parser("system", help="Show local CPU cores, RAM, GPUs and VRAM")
    for name, description in (
        ("check", "Audit all input pairs and preview filters"),
        ("clean", "Write new aligned files and a rejection report"),
        ("train", "Fit a translation model and export a package"),
    ):
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument(
            "files",
            metavar="FILE",
            nargs="*",
            type=Path,
            help="source and target text files, or one ZIP with --from and --to",
        )
        p.add_argument(
            "--pairs",
            type=Path,
            action="append",
            help="two-column TSV without a header (requires --from and --to)",
        )
        p.add_argument(
            "--config",
            type=Path,
            help="TOML with optional weighted [[sources]] and training settings. "
            "Relative input paths start at the TOML file's directory.",
        )
        p.add_argument(
            "--from",
            dest="src",
            metavar="CODE",
            help="source language (default: first file's suffix)",
        )
        p.add_argument(
            "--to",
            dest="tgt",
            metavar="CODE",
            help="target language (default: second file's suffix)",
        )
        p.add_argument(
            "--characters", choices=["normal"], help="filter unusual Unicode symbols"
        )
        p.add_argument(
            "--allow-src",
            default="",
            help="extra source characters for --characters normal",
        )
        p.add_argument(
            "--allow-tgt",
            default="",
            help="extra target characters for --characters normal",
        )
        p.add_argument(
            "--max-length-diff-pct",
            type=float,
            metavar="PERCENT",
            help="relative to the longer side, ignoring whitespace",
        )
        p.add_argument(
            "--deduplicate",
            action="store_true",
            help="drop repeated pairs using temporary disk",
        )
        p.add_argument(
            "--normalize-whitespace",
            action="store_true",
            help="trim and collapse whitespace",
        )
        p.add_argument(
            "--threads",
            type=int,
            help="parallel cleaning workers and CPU threads for training (default: 4)",
        )
        p.add_argument(
            "--max-rows",
            type=int,
            metavar="N",
            help="read the first N input pairs across sources before filtering (default: all outside demo)",
        )
        if name == "clean":
            p.add_argument(
                "--out",
                type=Path,
                required=True,
                help="new directory for cleaned files",
            )
        else:
            valid = p.add_mutually_exclusive_group()
            valid.add_argument(
                "--validation",
                type=Path,
                nargs=2,
                metavar=("SRC", "TGT"),
                help="external validation files in the training direction",
            )
            valid.add_argument(
                "--validation-pairs",
                type=Path,
                metavar="TSV",
                help="external validation pairs in a two-column TSV",
            )
        if name == "train":
            p.add_argument(
                "--mode",
                choices=["demo", "auto", "custom"],
                help="short demo, automatic sizing, or custom (default with training overrides)",
            )
            p.add_argument(
                "--preset",
                choices=PRESETS,
                help="choose a model size (default: based on data)",
            )
            p.add_argument(
                "--plan-only",
                action="store_true",
                help="estimate settings and memory before tokenization and training",
            )
            p.add_argument(
                "--clean",
                action="store_true",
                help="drop rejected pairs (required for filters)",
            )
            p.add_argument(
                "--run",
                type=Path,
                help="new run directory (default: unique directory under runs/)",
            )
            p.add_argument(
                "--resume",
                type=Path,
                metavar="RUN_OR_STEP",
                help="continue a trusted Pairtrain run or checkpoints/step_N in a new directory",
            )
            p.add_argument(
                "--max-steps",
                type=int,
                metavar="N",
                help="total updates including steps already completed on resume",
            )
            p.add_argument(
                "--mixed-precision",
                choices=["fp16", "bf16"],
                nargs="?",
                const="fp16",
                help="enable automatic mixed precision (fp16 on CUDA, bf16 on CPU or CUDA)",
            )
            p.add_argument(
                "--device",
                choices=["cpu", "cuda"],
                help="train on CPU (default) or test VRAM and train on the first visible GPU",
            )
    test = commands.add_parser(
        "translate", help="Try a local package on CPU, one sentence per argument"
    )
    test.add_argument("archive", type=Path, help="path to a trusted .argosmodel file")
    test.add_argument("text", nargs="+", help="one sentence per argument")
    return root


def audit(corpora, filters, report, out, **options):
    if out is None:
        process_corpus(corpora, filters, report, **options)
        return
    if out.exists():
        raise ValueError(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        process_corpus(corpora, filters, report, out_dir=stage, **options)
        if report.kept:
            (stage / "report.json").write_text(
                json.dumps(report.summary(), indent=2), encoding="utf-8"
            )
            stage.rename(out)


def train(args, corpora, filters, report, config):
    custom = any(config.get(section) for section in FIELDS)
    if args.mode is None:
        args.mode = "custom" if custom else "auto"
    if args.mode == "demo" and args.preset:
        raise ValueError("Demo has a fixed model. Use --preset without --mode demo.")
    if args.mode == "custom" and not args.config and not custom:
        raise ValueError("--mode custom requires --config or a training override.")
    if custom and args.mode != "custom":
        raise ValueError(
            "Model, training, SentencePiece and export overrides require custom mode. "
            "Omit --mode or use --mode custom."
        )
    if not args.clean and filters != Filters():
        raise ValueError("Use --clean to apply filters during training.")
    args.device = args.device or "cpu"
    compute_dtype(config.get("training", {}), args.device)
    if args.plan_only:
        if args.device == "cuda":
            training_gpu(inventory())
        process_corpus(
            corpora,
            filters,
            report,
            demo=args.mode == "demo",
            threads=args.threads,
            max_rows=args.max_rows,
        )
        if report.reasons and not args.clean:
            raise ValueError("Unsafe rows found. Fix them or use --clean.")
        process_validation(
            args.validation, filters, report, threads=args.threads, clean=args.clean
        )
        plan = resolve(
            args.mode,
            report.kept,
            config,
            preset=args.preset,
            valid=True if report.validation else None,
        )
        if report.validation:
            plan["validation"] = report.validation.summary()
        plan["sources"] = report.training_sources(tokenized=False)
        plan["threads"] = args.threads
        check_memory(
            plan, inventory() if args.device == "cuda" else system_info(), args.device
        )
        return {"estimate_before_tokenization": True, "plan": plan}
    from .training import run

    return run(corpora, filters, report, args, config)


def main(argv=None):
    args = parser().parse_args(argv)
    report = Report()
    try:
        if args.action == "system":
            system = inventory()
            print(describe(system), file=sys.stderr)
            print(json.dumps(system, indent=2))
            return 0
        if args.action == "translate":
            from .export import translate

            for sentence in translate(args.archive, args.text):
                print(sentence)
            return 0
        if args.pairs and len(args.pairs) > 1:
            raise ValueError("Use [[sources]] in --config for multiple TSV files.")
        config = overrides(args.config)
        if args.threads is None and not getattr(args, "resume", None):
            args.threads = 4
        if (args.threads is not None and args.threads < 1) or (
            args.max_rows is not None and args.max_rows < 1
        ):
            raise ValueError("--threads and --max-rows must be positive.")
        diff = args.max_length_diff_pct
        if diff is not None and not 0 <= diff <= 100:
            raise ValueError("Length difference must be between 0 and 100.")
        if (args.allow_src or args.allow_tgt) and not args.characters:
            raise ValueError("Character exceptions require --characters normal.")
        filters = Filters(
            bool(args.characters),
            diff,
            args.allow_src,
            args.allow_tgt,
            args.normalize_whitespace,
            args.deduplicate,
        )
        if args.action == "train":
            if args.max_steps is not None:
                if args.max_steps < 1:
                    raise ValueError("--max-steps must be positive.")
                config.setdefault("training", {})["max_steps"] = args.max_steps
            if args.mixed_precision:
                config.setdefault("training", {})["mixed_precision"] = (
                    args.mixed_precision
                )
            if args.resume:
                from .training import resume

                print(json.dumps(resume(args, config, filters), indent=2))
                return 0
        corpora = input_corpora(
            config,
            args.config,
            args.files,
            args.pairs[0] if args.pairs else None,
            args.src,
            args.tgt,
        )
        if args.action != "clean":
            if args.validation or args.validation_pairs:
                if "validation" in config:
                    raise ValueError(
                        "Specify validation data in the TOML file or on the command line."
                    )
                args.validation = (
                    Corpus.resolve(
                        args.validation or [],
                        args.validation_pairs,
                        corpora[0].src,
                        corpora[0].tgt,
                    ),
                )
            else:
                args.validation = validation_corpora(config, args.config, corpora[0])
        output = {
            "inputs": [str(p) for c in corpora for p in c.paths],
            "direction": [corpora[0].src, corpora[0].tgt],
        }
        if len(corpora) == 1 and corpora[0].members:
            output["members"] = corpora[0].members
        if args.action == "train":
            output.update(train(args, corpora, filters, report, config))
        else:
            audit(
                corpora,
                filters,
                report,
                getattr(args, "out", None),
                threads=args.threads,
                max_rows=args.max_rows,
            )
            if args.action == "check":
                process_validation(
                    args.validation, filters, report, threads=args.threads
                )
        print(json.dumps({**output, "report": report.summary()}, indent=2))
        invalid = any(
            not part.kept or part.reasons
            for part in (report, report.validation)
            if part
        )
        return int(not report.kept or (args.action == "check" and invalid))
    except (ImportError, *DATA_ERRORS) as error:
        if report.rows:
            print(json.dumps(report.summary(), indent=2), file=sys.stderr)
        print(f"pairtrain: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
