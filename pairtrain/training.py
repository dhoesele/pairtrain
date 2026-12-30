"""Eole adapter. Training dependencies are optional for the data tools."""
import json
import logging
import os
import sys
import tempfile
import time
import warnings
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from .hardware import describe, system_info
from .memory import calculation, check_memory, is_cuda_oom, measure_cuda
from .prepare import prepare
from .settings import bucket_size, resolve


def eole_config(plan, root, device):
    m, t = plan["model"], plan["training"]
    vocab = str(root / "vocab.txt")
    size = plan["pieces"] + 4

    def dataset(name, weight):
        return dict(path_src=str(root / f"{name}.src"), path_tgt=str(root / f"{name}.tgt"), weight=weight)

    # Eole restarts each training iterator independently. Empty iterators cannot be sampled.
    if "sources" in plan:
        data = {s["name"]: dataset(s["name"], s["weight"]) for s in plan["sources"] if s["pairs"]}
    else:
        data = {"train": dataset("train", 1)}
    weighted = any(source["weight"] != 1 for source in data.values())
    if plan["counts"].get("valid"):
        data["valid"] = dataset("valid", 1)
    model = dict(
        architecture="transformer", hidden_size=m["hidden_size"], heads=m["heads"],
        transformer_ff=m["feed_forward_size"],
        encoder={"layers": m["encoder_layers"]}, decoder={"layers": m["decoder_layers"]},
        embeddings=dict(word_vec_size=m["hidden_size"], position_encoding_type="SinusoidalInterleaved"),
        share_embeddings=True, share_decoder_embeddings=True,
    )
    training = dict(
        model_path=str(root / "checkpoints"), world_size=1, gpu_ranks=[] if device == "cpu" else [0],
        compute_dtype="fp32", use_amp=False, optim="adamw", decay_method="none",
        learning_rate=t["learning_rate"], train_steps=t["max_steps"],
        valid_steps=t["validation_interval"], save_checkpoint_steps=t["validation_interval"],
        early_stopping=t["early_stopping"] if "valid" in data else 0, early_stopping_criteria=["ppl"],
        keep_checkpoint=2, batch_type="tokens", batch_size=t["batch_tokens"],
        valid_batch_size=t["batch_tokens"], bucket_size=bucket_size(plan),
        adjust_corpus_weights=weighted,
        num_workers=0, accum_count=[t["accumulation"]], accum_steps=[0],
        normalization="tokens", dropout=[t["dropout"]], attention_dropout=[t["dropout"]],
    )
    interval = min(t["max_steps"], max(100, t["max_steps"] // 200))
    return dict(seed=t["seed"], report_every=interval,
                src_vocab=vocab, tgt_vocab=vocab, share_vocab=True, vocab_size_multiple=1,
                src_vocab_size=size, tgt_vocab_size=size, transforms=[], data=data,
                model=model, training=training)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
            example = dict(src={"src_ids": [token] * length},
                           tgt={"tgt_ids": [vocab["<s>"]] + [token] * (length - 2) + [vocab["</s>"]]},
                           cid=next(iter(settings["data"])), cid_line_number=0, sco=1.0)
            batch = [(example, i) for i in range(rows)]
            # Bound the trial because Eole can skip an OOM update without advancing the step.
            batches = ((tensorify(context.vocabs, batch, device), 0)
                       for _ in range(2 * plan["training"]["accumulation"]))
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
            return record.getMessage().startswith(("Step ", "Validation ", "Saving checkpoint",
                                                   "Training finished", "Best model found"))
        if record.levelno == logging.WARNING:
            if record.getMessage().startswith("OOM occurred - skipping gradient update"):
                raise RuntimeError("CUDA out of memory. Eole skipped an optimizer update.")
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


class BestCheckpoint:
    """Keep the lowest validation perplexity even after Eole rotates its two checkpoints."""

    def __init__(self, directory):
        self.directory = directory
        self.step = self.saved = None
        self.perplexity = float("inf")

    def __call__(self, event):
        score = event.validation_perplexity
        if score is None:
            return
        if score < self.perplexity:
            self.step, self.perplexity = event.step, score
        elif self.saved != self.step:
            # Eole calls us before saving the current step. The previous best
            # exists now, but could be rotated out on the next save.
            best = self.directory / "best"
            best.mkdir(exist_ok=True)
            source = self.directory / f"step_{self.step}"
            with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
                for file in source.iterdir():
                    if file.suffix in {".json", ".safetensors"}:
                        link = Path(tmp) / file.name
                        os.link(file, link)
                        link.replace(best / file.name)
            self.saved = self.step

    def select(self, outcome):
        if self.step is None:
            return outcome.checkpoint, outcome.step
        folder = "best" if self.step == self.saved else f"step_{self.step}"
        return self.directory / folder, self.step


def run(corpora, filters, report, args, config):
    start = time.monotonic()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("EOLE_TORCH_COMPILE", "0")
    try:
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Use --device cpu or GPU-enabled PyTorch. "
                             "Run pairtrain system to inspect detected devices.")
        with warnings.catch_warnings():
            if args.device == "cpu":
                warnings.filterwarnings("ignore", r"Could not import (eole\._ops|flash_attn)", RuntimeWarning)
            import sentencepiece as spm
            from ctranslate2.converters.eole_ct2 import EoleConverter
            from eole.config.run import TrainConfig
            from eole.training import train
    except ImportError as error:
        raise RuntimeError(f"Training dependencies missing ({error}). See README for CPU setup.") from error
    corpus = corpora[0]
    if args.run:
        root = args.run.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        Path("runs").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=f"{corpus.src}-{corpus.tgt}-", dir="runs")).resolve()
    print(f"Run directory {root}", file=sys.stderr)
    system = system_info(torch)
    print(describe(system), file=sys.stderr)
    estimate = resolve(args.mode, None, config, preset=args.preset)
    estimate.update(threads=args.threads, estimate_before_tokenization=True)
    try:
        check_memory(estimate, system, args.device)
    except ValueError:
        save(root / "plan.json", estimate)
        raise
    torch.set_num_threads(args.threads)
    print("Checking aligned input", file=sys.stderr)
    with training_log():
        plan, tokenizer = prepare_plan(corpora, filters, report, args, config, root, spm, torch)
        settings = eole_config(plan, root, args.device)
        save(root / "eole.json", settings)
        print(f"Training {plan['preset']} on {args.device} with {plan['pairs']:,} pairs "
              f"({plan['parameters']:,} parameters, {plan['training']['max_steps']:,} steps)", file=sys.stderr)
        best = BestCheckpoint(root / "checkpoints")
        try:
            outcome = train(TrainConfig(**settings),
                            on_progress=best if settings["training"]["early_stopping"] else None)
        except (RuntimeError, MemoryError) as error:
            if args.device == "cuda" and is_cuda_oom(error, torch.cuda):
                resource = "VRAM"
            elif isinstance(error, MemoryError) or "can't allocate memory" in str(error).lower():
                resource = "RAM"
            else:
                raise
            raise RuntimeError(f"{resource} ran out after preflight. Training stopped to avoid "
                               f"skipping data. Check {root / 'checkpoints'} for completed checkpoints.\n"
                               f"{calculation(plan)}\n{error}") from error
        checkpoint, selected = best.select(outcome)
        if not checkpoint or not (checkpoint / "config.json").exists():
            raise RuntimeError(f"Training did not produce {checkpoint}.")
        from .export import export
        result = export(EoleConverter(str(checkpoint)), root, plan, tokenizer, corpus, args.threads)
    result.update(seconds=round(time.monotonic() - start, 2), preset=plan["preset"],
                  steps=outcome.step, stopped_early=outcome.stopped_early, selected_step=selected,
                  plan=str(root / "plan.json"))
    if best.step is not None:
        result["best_validation_perplexity"] = best.perplexity
    save(root / "result.json", result)
    return result


def prepare_plan(corpora, filters, report, args, config, root, spm, torch):
    try:
        plan, tokenizer = prepare(corpora, filters, report, args, config, root, spm)
    finally:
        save(root / "report.json", report.summary())
    if report.reasons:
        print(f"Dropped {report.rows - report.kept:,} pairs during validation.", file=sys.stderr)
    plan["threads"] = args.threads
    plan["admitted"] = False
    try:
        check_memory(plan, system_info(torch), args.device)
        if args.device == "cuda":
            print("Testing GPU memory with two disposable updates", file=sys.stderr)
            peak = measure_cuda(plan, torch.cuda, lambda: trial(plan, root, "cuda"))
            check_memory(plan, system_info(torch), args.device, peak)
        plan["admitted"] = True
        for resource, cost in plan["memory"].items():
            print(f"{resource} check passed, {cost['required_bytes'] / 2**30:.2f} GiB required "
                  f"of {cost['budget_bytes'] / 2**30:.2f} GiB budget", file=sys.stderr)
    finally:
        save(root / "plan.json", plan)
    return plan, tokenizer
