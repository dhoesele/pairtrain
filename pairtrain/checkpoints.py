"""Retain resumable Eole steps and build a separate inference checkpoint."""

import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .data import LANG, training_name

WEIGHTS = "model.00.safetensors"
STEP = re.compile(r"step_([1-9][0-9]*)")
INFERENCE = ("config.json", "vocab.json", WEIGHTS)
PAYLOAD = (*INFERENCE, "optimizer.pt", "state.pt")
RESUMABLE = (*PAYLOAD, "progress.json")
MUTABLE = {
    "max_steps",
    "keep_checkpoints",
    "average_checkpoints",
    "checkpoint_selection",
}


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def prepared_files(plan):
    yield "sentencepiece.model"
    yield "vocab.txt"
    for split in ("valid", "test"):
        yield f"{split}.tsv"
        yield f"{split}.src"
        yield f"{split}.tgt"
    for i, source in enumerate(plan["sources"]):
        if source["name"] != training_name(i):
            raise ValueError("Invalid training source in saved plan.")
        if source["pairs"]:
            yield f"{training_name(i)}.src"
            yield f"{training_name(i)}.tgt"


def fingerprint(root, plan):
    """Bind the optimizer and vocabulary to the exact prepared splits and training options."""
    keys = (
        "direction",
        "model",
        "sentencepiece",
        "sources",
        "pairs",
        "pieces",
        "counts",
    )
    spec = {key: plan[key] for key in keys}
    spec["training"] = {k: v for k, v in plan["training"].items() if k not in MUTABLE}
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    for name in prepared_files(plan):
        with (root / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _progress(folder, step=None):
    """A full step needs optimizer and restart state. A pinned best only needs inference files."""
    try:
        info = read(folder / "progress.json")
        if (
            not isinstance(info, dict)
            or type(info.get("step")) is not int
            or info["step"] < 1
            or (step is not None and info["step"] != step)
            or not isinstance(info.get("sizes"), dict)
            or not isinstance(info.get("stopped_early"), bool)
            or not isinstance(info.get("fingerprint"), str)
        ):
            raise ValueError("Invalid progress record.")
        score = info["validation_perplexity"]
        if (score is not None or step is None) and (
            type(score) not in (int, float) or not math.isfinite(score) or score <= 0
        ):
            raise ValueError("Invalid validation perplexity.")
        for name in INFERENCE if step is None else PAYLOAD:
            path = folder / name
            size = path.stat().st_size
            if not path.is_file() or not size or size != info["sizes"].get(name):
                raise ValueError(f"Invalid file size for {name}.")
        return info
    except (OSError, KeyError, ValueError, OverflowError) as error:
        print(f"Skipping incomplete checkpoint {folder}: {error}", file=sys.stderr)
        return None


def steps(directory, *, through=None):
    """Ignore aliases, staging directories and incomplete saves. Order by numeric step."""
    found = {}
    for folder in directory.iterdir():
        match = STEP.fullmatch(folder.name)
        if not match or folder.is_symlink() or not folder.is_dir():
            continue
        step = int(match[1])
        if through is not None and step > through:
            continue
        if _progress(folder, step):
            found[step] = folder
    return dict(sorted(found.items()))


def recovery(path, config):
    """Read a run or an explicit step without modifying the original run."""
    path = path.resolve()
    requested = None
    match = STEP.fullmatch(path.name)
    if match and path.parent.name == "checkpoints":
        requested = int(match[1])
        root = path.parent.parent
    else:
        root = path.parent if path.name == "checkpoints" else path
    if not (root / "plan.json").is_file() or not (root / "checkpoints").is_dir():
        raise ValueError(
            f"Expected a Pairtrain run or checkpoints/step_N with --resume: {path}"
        )
    plan = read(root / "plan.json")
    if not plan.get("fingerprint") or not plan.get("admitted"):
        raise ValueError(f"Run lacks a prepared recovery plan: {root}")
    src, tgt = plan["direction"]
    if (
        not all(isinstance(code, str) and LANG.fullmatch(code) for code in (src, tgt))
        or src.lower() == tgt.lower()
    ):
        raise ValueError("Invalid language direction in saved plan.")
    training = plan["training"]
    for section, fields in config.items():
        if section == "export":
            plan["export"].update(fields)
        elif section == "training" and fields.keys() <= MUTABLE:
            training.update(fields)
        else:
            raise ValueError(
                "Resume accepts only max_steps, keep_checkpoints, average_checkpoints, "
                "checkpoint_selection and export precision overrides."
            )
    if training["average_checkpoints"] > training["keep_checkpoints"]:
        raise ValueError(
            "training.average_checkpoints cannot exceed training.keep_checkpoints."
        )
    available = steps(root / "checkpoints", through=requested)
    if not available or (requested and requested not in available):
        raise ValueError(f"No complete resumable checkpoint at {path}.")
    step = max(available)
    if training["max_steps"] < step:
        raise ValueError(f"max_steps must be at least the completed step {step}.")
    retained = list(available.values())[-training["keep_checkpoints"] :]
    if any(
        read(p / "progress.json")["fingerprint"] != plan["fingerprint"]
        for p in retained
    ):
        raise ValueError("Checkpoint does not match the saved plan.")
    if fingerprint(root, plan) != plan["fingerprint"]:
        raise ValueError(
            "Saved settings, tokenizer or prepared data changed since checkpointing."
        )
    stopped = read(available[step] / "progress.json")["stopped_early"]
    finished = training["max_steps"] == step or (
        stopped and "max_steps" not in config.get("training", {})
    )
    plan["resume"] = {
        "checkpoint": str(available[step]),
        "step": step,
        "export_only": finished,
    }
    return root, plan, retained


def stage_recovery(root, source, plan, retained):
    """Link immutable inputs. Only the new run's step directories participate in rotation."""
    for name in prepared_files(plan):
        link_or_copy(source / name, root / name)
    directory = root / "checkpoints"
    directory.mkdir()
    for previous in retained:
        target = directory / previous.name
        target.mkdir()
        for name in RESUMABLE:
            link_or_copy(previous / name, target / name)
    best = source / "checkpoints" / "best"
    if best.is_dir():
        info = _progress(best)
        if (
            info
            and info["step"] <= plan["resume"]["step"]
            and info["fingerprint"] == plan["fingerprint"]
        ):
            preserve(best, directory / "best")


def preserve(source, destination):
    """Pin only the inference files so a later save can rotate the optimizer out."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        for file in source.iterdir():
            if file.suffix in {".json", ".safetensors"}:
                link_or_copy(file, stage / file.name)
        # Never mix one step's weights with another's score. The source step
        # is still available for recovery until this promotion has finished.
        if destination.exists():
            destination.rename(Path(tmp) / "old")
        stage.rename(destination)


class BestCheckpoint:
    """Protect the best early-stopping weights even with very short retention."""

    def __init__(self, directory):
        self.directory = directory
        self.step = self.saved = None
        self.perplexity = float("inf")

    def __call__(self, event):
        score = event.validation_perplexity
        if score is None:
            return
        if not math.isfinite(score) or score <= 0:
            raise ValueError(f"Invalid validation perplexity at step {event.step}.")
        if score < self.perplexity:
            self.step, self.perplexity = event.step, score
        elif self.saved != self.step:
            # Progress precedes the save. The previous best is still available here.
            preserve(self.directory / f"step_{self.step}", self.directory / "best")
            self.saved = self.step

    def select(self, outcome):
        if self.step is None:
            return outcome.checkpoint, outcome.step
        folder = "best" if self.step == self.saved else f"step_{self.step}"
        return self.directory / folder, self.step


def candidates(directory, training):
    """Rank the retained window by validation perplexity or recency."""
    paths = steps(directory)
    best = directory / "best"
    if training["early_stopping"] and best.is_dir():
        info = _progress(best)
        if info:
            paths.setdefault(info["step"], best)
    ranked = []
    for step, path in paths.items():
        score = read(path / "progress.json")["validation_perplexity"]
        ranked.append((step, score, path))
    ranked.sort(key=lambda item: -item[0])
    scored = [item for item in ranked if item[1] is not None and math.isfinite(item[1])]
    if not ranked:
        raise ValueError("Training did not produce any complete checkpoints.")
    if training["checkpoint_selection"] == "best" and scored:
        ranked = sorted(scored, key=lambda item: item[1])
    return ranked[: training["average_checkpoints"]]


def average(paths, output):
    """Accumulate one CPU tensor at a time from each memory-mapped checkpoint."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    sums = {}
    vocab = read(paths[0] / "vocab.json")
    for index, path in enumerate(paths):
        if read(path / "vocab.json") != vocab:
            raise ValueError(f"Incompatible vocabulary in {path}.")
        with safe_open(path / WEIGHTS, framework="pt", device="cpu") as source:
            names = source.keys()
            if index and set(names) != sums.keys():
                raise ValueError(f"Incompatible model tensors in {path}.")
            for name in names:
                tensor = source.get_tensor(name)
                if not index:
                    dtype = (
                        torch.float32 if tensor.is_floating_point() else tensor.dtype
                    )
                    sums[name] = tensor.to(dtype=dtype, copy=True)
                    continue
                total = sums[name]
                if (
                    total.shape != tensor.shape
                    or total.is_floating_point() != tensor.is_floating_point()
                ):
                    raise ValueError(f"Incompatible tensor {name} in {path}.")
                if tensor.is_floating_point():
                    total.add_(tensor)
                elif not torch.equal(total, tensor):
                    raise ValueError(
                        f"Incompatible non-floating tensor {name} in {path}."
                    )
    for total in sums.values():
        if total.is_floating_point():
            total.div_(len(paths))
    save_file(sums, output)


def for_export(directory, plan):
    """CTranslate2 reads the checkpoint compute dtype even for an FP32 conversion."""
    selected = candidates(directory, plan["training"])
    first, score, source = selected[0]
    details = {"selected_step": first, "selected_steps": [item[0] for item in selected]}
    if score is not None and plan["training"]["checkpoint_selection"] == "best":
        details["best_validation_perplexity"] = score
    target = directory / ("average" if len(selected) > 1 else "selected")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        config = read(source / "config.json")
        config["training"].pop("train_from", None)
        config["training"].update(compute_dtype="fp32", use_amp=False)
        save(stage / "config.json", config)
        link_or_copy(source / "vocab.json", stage / "vocab.json")
        if len(selected) > 1:
            average([item[2] for item in selected], stage / WEIGHTS)
            details["averaged_steps"] = details["selected_steps"]
        else:
            link_or_copy(source / WEIGHTS, stage / WEIGHTS)
        stage.rename(target)
    return target, details
