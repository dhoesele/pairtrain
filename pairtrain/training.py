"""Eole adapter. Training dependencies are optional for the data tools."""

import logging
import os
import sys
import tempfile
import time
import warnings
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from .checkpoints import (
    BestCheckpoint,
    fingerprint,
    for_export,
    read,
    recovery,
    save,
    stage_recovery,
)
from .data import Corpus, Filters
from .hardware import describe, inventory, system_info
from .memory import calculation, check_memory, is_cuda_oom, measure_cuda
from .prepare import prepare
from .settings import bucket_size, compute_dtype, resolve

__all__ = [
    "BestCheckpoint",
    "admit",
    "eole_config",
    "prepare_plan",
    "resume",
    "run",
    "training_log",
    "trial",
]


def eole_config(plan, root, device):
    m, t = plan["model"], plan["training"]
    vocab = str(root / "vocab.txt")
    size = plan["pieces"] + 4

    def dataset(name, weight):
        return {
            "path_src": str(root / f"{name}.src"),
            "path_tgt": str(root / f"{name}.tgt"),
            "weight": weight,
        }

    # Eole restarts each training iterator independently. Empty iterators cannot be sampled.
    if "sources" in plan:
        data = {
            s["name"]: dataset(s["name"], s["weight"])
            for s in plan["sources"]
            if s["pairs"]
        }
    else:
        data = {"train": dataset("train", 1)}
    weighted = any(source["weight"] != 1 for source in data.values())
    if plan["counts"].get("valid"):
        data["valid"] = dataset("valid", 1)
    model = {
        "architecture": "transformer",
        "hidden_size": m["hidden_size"],
        "heads": m["heads"],
        "transformer_ff": m["feed_forward_size"],
        "encoder": {"layers": m["encoder_layers"]},
        "decoder": {"layers": m["decoder_layers"]},
        "embeddings": {
            "word_vec_size": m["hidden_size"],
            "position_encoding_type": "SinusoidalInterleaved",
        },
        "share_embeddings": True,
        "share_decoder_embeddings": True,
    }
    training = {
        "model_path": str(root / "checkpoints"),
        "world_size": 1,
        "gpu_ranks": [] if device == "cpu" else [0],
        "compute_dtype": compute_dtype(t, device),
        "use_amp": bool(t["mixed_precision"]),
        "optim": "adamw",
        "decay_method": t["schedule"],
        "learning_rate": t["learning_rate"],
        "train_steps": t["max_steps"],
        "valid_steps": t["validation_interval"],
        "save_checkpoint_steps": t["validation_interval"],
        "early_stopping": t["early_stopping"] if "valid" in data else 0,
        "early_stopping_criteria": ["ppl"],
        "keep_checkpoint": t["keep_checkpoints"],
        "batch_type": "tokens",
        "batch_size": t["batch_tokens"],
        "valid_batch_size": t["batch_tokens"],
        "bucket_size": bucket_size(plan),
        "adjust_corpus_weights": weighted,
        "num_workers": 0,
        "accum_count": [t["accumulation"]],
        "accum_steps": [0],
        "normalization": "tokens",
        "dropout": [t["dropout"]],
        "attention_dropout": [t["dropout"]],
    }
    if t["schedule"] == "noam":
        training["warmup_steps"] = t["warmup_steps"]
    interval = min(t["max_steps"], max(100, t["max_steps"] // 200))
    return {
        "seed": t["seed"],
        "report_every": interval,
        "src_vocab": vocab,
        "tgt_vocab": vocab,
        "share_vocab": True,
        "vocab_size_multiple": 1,
        "src_vocab_size": size,
        "tgt_vocab_size": size,
        "transforms": [],
        "data": data,
        "model": model,
        "training": training,
    }


def trial(plan, root, device):
    """Run two disposable updates so AdamW state is resident on the second pass."""
    from eole.config.run import TrainConfig
    from eole.inputters.text_utils import tensorify
    from eole.training.worker import configure_process, prepare_trainer

    settings = eole_config(plan, root, device)
    training = settings["training"]
    training["early_stopping"] = 0
    length = plan["training"]["max_length"]
    rows = (training["batch_size"] + length - 1) // length
    device_id = 0 if device == "cuda" else -1
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        training["model_path"] = scratch
        config = TrainConfig(**settings)
        configure_process(config, device_id)
        context, trainer = prepare_trainer(config, device_id)
        trainer.model_saver = None
        try:
            vocab = context.vocabs["tgt"]
            token = len(vocab) - 1
            example = {
                "src": {"src_ids": [token] * length},
                "tgt": {
                    "tgt_ids": [vocab["<s>"]] + [token] * (length - 2) + [vocab["</s>"]]
                },
                "cid": next(iter(settings["data"])),
                "cid_line_number": 0,
                "sco": 1.0,
            }
            batch = [(example, i) for i in range(rows)]
            # Bound the trial because Eole can skip an OOM update without advancing the step.
            batches = (
                (tensorify(context.vocabs, batch, device), 0)
                for _ in range(2 * plan["training"]["accumulation"])
            )
            start = trainer.optim.training_step
            trainer.train(batches, train_steps=2, save_checkpoint_steps=0)
            if trainer.optim.training_step != start + 2:
                raise RuntimeError("CUDA out of memory during the training trial.")
        finally:
            trainer.report_manager.close()


@contextmanager
def training_log():
    """Keep useful progress, the first warning per site and every error."""
    logger = logging.getLogger("eole")
    counts = Counter()

    def show(record):
        if record.levelno < logging.WARNING:
            return record.getMessage().startswith(
                (
                    "Step ",
                    "Validation ",
                    "Saving checkpoint",
                    "Training finished",
                    "Best model found",
                )
            )
        if record.levelno == logging.WARNING:
            if record.getMessage().startswith(
                "OOM occurred - skipping gradient update"
            ):
                raise RuntimeError(
                    "CUDA out of memory. Eole skipped an optimizer update."
                )
            # Group by call site so row numbers in warnings cannot grow the cache.
            key = (record.pathname, record.lineno)
            counts[key] += 1
            return counts[key] == 1
        return True

    logger.addFilter(show)
    try:
        with redirect_stdout(sys.stderr):
            yield
    finally:
        logger.removeFilter(show)
        repeats = sum(counts.values()) - len(counts)
        if repeats:
            print(f"Summarized {repeats:,} repeated Eole warnings.", file=sys.stderr)


def resume(args, config, filters):
    if (
        args.files
        or args.pairs
        or args.src
        or args.tgt
        or args.mode
        or args.preset
        or args.clean
        or args.validation
        or args.validation_pairs
        or filters != Filters()
        or args.max_rows
    ):
        raise ValueError(
            "--resume reuses prepared inputs and settings. Omit files, filters, language, "
            "mode, preset and validation options."
        )
    try:
        source, plan, retained = recovery(args.resume, config)
        args.device = args.device or plan["device"]
        args.threads = args.threads or plan["threads"]
        plan["threads"] = args.threads
        report = read(source / "report.json")
        output = {
            "direction": plan["direction"],
            "inputs": plan["inputs"],
            "report": report,
        }
        corpus = Corpus((), *plan["direction"])
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid recovery data in {args.resume}: {error}") from error
    if args.plan_only:
        check_memory(
            plan, inventory() if args.device == "cuda" else system_info(), args.device
        )
        output.update(estimate_before_tokenization=False, plan=plan)
    else:
        output.update(
            run(
                (corpus,),
                filters,
                report,
                args,
                config,
                prepared=(source, plan, retained),
            )
        )
    return output


def run(corpora, filters, report, args, config, *, prepared=None):
    start = time.monotonic()
    export_only = bool(prepared and prepared[1]["resume"]["export_only"])
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("EOLE_TORCH_COMPILE", "0")
    try:
        import torch

        if not export_only and args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "CUDA unavailable. Use --device cpu or GPU-enabled PyTorch. "
                "Run pairtrain system to inspect detected devices."
            )
        with warnings.catch_warnings():
            if args.device == "cpu" or export_only:
                warnings.filterwarnings(
                    "ignore",
                    r"Could not import (eole\._ops|flash_attn)",
                    RuntimeWarning,
                )
            import sentencepiece as spm
            from ctranslate2.converters.eole_ct2 import EoleConverter
            from eole.config.run import TrainConfig

            from .backend import train
    except ImportError as error:
        raise RuntimeError(
            f"Training dependencies missing ({error}). See README for CPU setup."
        ) from error
    options = prepared[1]["training"] if prepared else config.get("training", {})
    if not export_only and compute_dtype(options, args.device) == "bf16":
        if args.device == "cuda" and not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise ValueError(
                "GPU 0 does not support native BF16. Choose fp16 or disable mixed precision."
            )
        # Eole chooses its autocast context from visible accelerators even for
        # a CPU model. Avoid reporting BF16 when CPU autocast would be skipped.
        if args.device == "cpu" and (
            torch.cuda.is_available() or torch.backends.mps.is_available()
        ):
            raise ValueError(
                "CPU BF16 requires a CPU-only runtime. Hide visible accelerators or use FP32."
            )
    corpus = corpora[0]
    if args.run:
        root = args.run.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        Path("runs").mkdir(exist_ok=True)
        root = Path(
            tempfile.mkdtemp(prefix=f"{corpus.src}-{corpus.tgt}-", dir="runs")
        ).resolve()
    print(f"Run directory {root}", file=sys.stderr)
    system = system_info(torch)
    print(describe(system), file=sys.stderr)
    torch.set_num_threads(args.threads)
    with training_log():
        if prepared:
            source, plan, retained = prepared
            print(f"Recovering {plan['resume']['checkpoint']}", file=sys.stderr)
            stage_recovery(root, source, plan, retained)
            save(root / "report.json", report)
            tokenizer = spm.SentencePieceProcessor(
                model_file=str(root / "sentencepiece.model")
            )
            admit(plan, args, root, torch)
        else:
            estimate = resolve(args.mode, None, config, preset=args.preset)
            estimate.update(threads=args.threads, estimate_before_tokenization=True)
            try:
                check_memory(estimate, system, args.device)
            except ValueError:
                save(root / "plan.json", estimate)
                raise
            print("Checking aligned input", file=sys.stderr)
            plan, tokenizer = prepare_plan(
                corpora, filters, report, args, config, root, spm, torch
            )
        if export_only:
            progress = read(retained[-1] / "progress.json")
            step, stopped = progress["step"], progress["stopped_early"]
        else:
            settings = eole_config(plan, root, args.device)
            if prepared:
                settings["training"]["train_from"] = plan["resume"]["checkpoint"]
            save(root / "eole.json", settings)
            target = plan["training"]["max_steps"]
            print(
                f"Training {plan['preset']} on {args.device} with {plan['pairs']:,} pairs "
                f"({plan['parameters']:,} parameters, {target:,} steps)",
                file=sys.stderr,
            )
            try:
                outcome = train(TrainConfig(**settings), plan)
                step, stopped = outcome.step, outcome.stopped_early
            except (RuntimeError, MemoryError) as error:
                if args.device == "cuda" and is_cuda_oom(error, torch.cuda):
                    resource = "VRAM"
                elif (
                    isinstance(error, MemoryError)
                    or "can't allocate memory" in str(error).lower()
                ):
                    resource = "RAM"
                else:
                    raise
                raise RuntimeError(
                    f"{resource} ran out after preflight. Training stopped to avoid "
                    f"skipping data. Check {root / 'checkpoints'} for completed checkpoints.\n"
                    f"{calculation(plan)}\n{error}"
                ) from error
        checkpoint, selection = for_export(root / "checkpoints", plan)
        print(
            f"Exporting checkpoint steps {selection['selected_steps']}", file=sys.stderr
        )
        from .export import export

        result = export(
            EoleConverter(str(checkpoint)), root, plan, tokenizer, corpus, args.threads
        )
    result.update(
        seconds=round(time.monotonic() - start, 2),
        preset=plan["preset"],
        steps=step,
        stopped_early=stopped,
        **selection,
        plan=str(root / "plan.json"),
    )
    if prepared:
        result["resume"] = plan["resume"]
    save(root / "result.json", result)
    return result


def prepare_plan(corpora, filters, report, args, config, root, spm, torch):
    try:
        plan, tokenizer = prepare(corpora, filters, report, args, config, root, spm)
    finally:
        save(root / "report.json", report.summary())
    if report.reasons:
        print(
            f"Dropped {report.rows - report.kept:,} pairs during validation.",
            file=sys.stderr,
        )
    if corpora:
        plan["direction"] = [corpora[0].src, corpora[0].tgt]
        plan["inputs"] = [str(p) for c in corpora for p in c.paths]
        plan["fingerprint"] = fingerprint(root, plan)
    admit(plan, args, root, torch)
    return plan, tokenizer


def admit(plan, args, root, torch):
    plan["threads"] = args.threads
    plan["admitted"] = False
    try:
        check_memory(plan, system_info(torch), args.device)
        if args.device == "cuda" and not plan.get("resume", {}).get("export_only"):
            print("Testing GPU memory with two disposable updates", file=sys.stderr)
            peak = measure_cuda(plan, torch.cuda, lambda: trial(plan, root, "cuda"))
            check_memory(plan, system_info(torch), args.device, peak)
        plan["admitted"] = True
        for resource, cost in plan["memory"].items():
            print(
                f"{resource} check passed, {cost['required_bytes'] / 2**30:.2f} GiB required "
                f"of {cost['budget_bytes'] / 2**30:.2f} GiB budget",
                file=sys.stderr,
            )
    finally:
        save(root / "plan.json", plan)
