"""Validate local datasets and resolve model settings from TOML and CLI options."""

import math
import tomllib
from pathlib import Path
from typing import NamedTuple

from .data import DATA_ERRORS, LANG, Corpus


class Preset(NamedTuple):
    minimum: int
    encoder: int
    decoder: int
    width: int
    heads: int
    vocab_size: int
    accumulation: int
    passes: int
    step_target: int
    patience: int


PRESETS = {
    "tiny": Preset(0, 4, 4, 256, 4, 4096, 1, 12, 30_000, 5),
    "small": Preset(1_000_000, 6, 6, 512, 8, 8192, 2, 6, 100_000, 5),
    "normal": Preset(10_000_000, 8, 6, 768, 12, 12288, 4, 4, 200_000, 0),
    "large": Preset(100_000_000, 12, 8, 1024, 16, 16384, 8, 2, 400_000, 0),
}
DEMO = Preset(0, 1, 1, 64, 2, 512, 1, 1, 400, 0)
TIERS = tuple(p[:5] for p in PRESETS.values())
SAMPLE_PAIRS = 100_000
SAMPLE_BYTES = 32 * 1024 * 1024


def _positive_int(value):
    return type(value) is int and value > 0


def _positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


FIELDS = {
    "model": {
        "encoder_layers": _positive_int,
        "decoder_layers": _positive_int,
        "hidden_size": _positive_int,
        "heads": _positive_int,
        "feed_forward_size": _positive_int,
    },
    "training": {
        "batch_tokens": _positive_int,
        "accumulation": _positive_int,
        "max_length": _positive_int,
        "vocab_size": _positive_int,
        "seed": lambda n: _positive_int(n) and n < 2**32,
        "dropout": lambda p: type(p) in (int, float) and 0 <= p < 1,
        "mixed_precision": lambda v: type(v) is bool or v in ("fp16", "bf16"),
        "learning_rate": _positive_number,
        "schedule": lambda v: v in ("none", "noam"),
        "warmup_steps": _positive_int,
        "max_steps": _positive_int,
        "validation_interval": _positive_int,
        "early_stopping": lambda n: type(n) is int and n >= 0,
        "keep_checkpoints": _positive_int,
        "average_checkpoints": _positive_int,
        "checkpoint_selection": lambda v: v in ("best", "last"),
    },
    "sentencepiece": {
        "sample_pairs": _positive_int,
        "sample_bytes": _positive_int,
        "split_digits": lambda v: type(v) is bool,
        "nbest_size": lambda n: type(n) is int and (n in (-1, 0) or 2 <= n <= 512),
        "alpha": _positive_number,
    },
    "export": {
        "precision": lambda v: v in ("float32", "int8"),
    },
}


def _validate_fields(section, fields):
    rules = FIELDS.get(section)
    if rules is None or not isinstance(fields, dict):
        raise ValueError(f"Unknown configuration section: {section}")
    for key, value in fields.items():
        validate = rules.get(key)
        if validate is None:
            raise ValueError(f"Unknown key: {section}.{key}")
        if not validate(value):
            raise ValueError(f"Invalid value for {section}.{key}: {value!r}")


def _validate_direction(fields):
    if (
        not isinstance(fields, dict)
        or set(fields) != {"from", "to"}
        or not all(
            isinstance(code, str) and LANG.fullmatch(code) for code in fields.values()
        )
        or fields["from"].lower() == fields["to"].lower()
    ):
        raise ValueError(
            "[data] requires exactly two distinct language codes, from and to."
        )


def _validate_sources(sources, section):
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"Provide at least one [[{section}]] table.")
    for index, entry in enumerate(sources, 1):
        label = f"{section}[{index}]"
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"{label} must be a nonempty [[{section}]] table.")
        keys = entry.keys() - ({"weight"} if section == "sources" else set())
        unknown = keys - {"source", "target", "pairs", "zip"}
        if unknown:
            raise ValueError(f"Unknown key: {label}.{min(unknown)}")
        if keys not in ({"source", "target"}, {"pairs"}, {"zip"}):
            raise ValueError(
                f"{label}: specify one input (source and target, pairs, or zip)."
            )
        for key in keys:
            path = entry[key]
            if (
                not isinstance(path, str)
                or not path.strip()
                or "\0" in path
                or "://" in path
            ):
                raise ValueError(f"{label}.{key} must be a nonempty local file path.")
        if "zip" in entry and Path(entry["zip"]).suffix.lower() != ".zip":
            raise ValueError(f"{label}.zip must name a .zip file.")
        if not _positive_int(entry.get("weight", 1)):
            raise ValueError(f"{label}.weight must be a positive integer.")


def overrides(path):
    if not path:
        return {}
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    for section, fields in values.items():
        match section:
            case "data":
                _validate_direction(fields)
            case "sources" | "validation":
                if section == "validation" and isinstance(fields, dict):
                    fields = values[section] = [fields]
                _validate_sources(fields, section)
            case _:
                _validate_fields(section, fields)

    training = values.get("training", {})
    if "warmup_steps" in training and training.get("schedule") != "noam":
        raise ValueError('training.warmup_steps requires schedule = "noam".')
    sp = values.get("sentencepiece", {})
    if "alpha" in sp and sp.get("nbest_size") == 0:
        raise ValueError(
            "sentencepiece.alpha requires sampling (nbest_size = -1 or at least 2)."
        )
    return values


def input_corpora(config, path, files, pairs, src, tgt):
    """Resolve local paths relative to their TOML file and enforce a single direction."""
    if "data" in config:
        data = config["data"]
        if (src and src != data["from"]) or (tgt and tgt != data["to"]):
            raise ValueError("--from and --to must agree with [data].")
        src, tgt = data["from"], data["to"]
    if "sources" not in config:
        return (Corpus.resolve(files, pairs, src, tgt),)
    if files or pairs:
        raise ValueError(
            "Use either [[sources]] or command-line files/--pairs, not both."
        )
    return _configured_corpora(config["sources"], "sources", path, src, tgt)


def validation_corpora(config, path, corpus):
    """Validation inherits the training direction, including for TSV and ZIP."""
    if "validation" not in config:
        return ()
    return _configured_corpora(
        config["validation"], "validation", path, corpus.src, corpus.tgt
    )


def _configured_corpora(entries, section, path, src, tgt):
    base = path.absolute().parent
    corpora = []
    for index, entry in enumerate(entries, 1):
        try:
            paths = [
                base / Path(entry[key]).expanduser()
                for key in ("source", "target", "zip")
                if key in entry
            ]
            tsv = base / Path(entry["pairs"]).expanduser() if "pairs" in entry else None
            corpus = Corpus.resolve(paths, tsv, src, tgt, weight=entry.get("weight", 1))
            if corpora and (corpus.src, corpus.tgt) != (corpora[0].src, corpora[0].tgt):
                raise ValueError("All sources must use the same language direction.")
            corpora.append(corpus)
        except DATA_ERRORS as exc:
            raise ValueError(f"{section}[{index}]: {exc}") from exc
    return tuple(corpora)


def bucket_size(plan):
    """Keep a small, heavily sampled source from wrapping within a training bucket.

    Eole drops repeated source sentences within a batch. Keep the expected draw
    from each dataset within its available rows so this doesn't erase its weight.
    """
    size = min(4096, plan["pairs"] or 0)
    active = [s for s in plan.get("sources", ()) if s["pairs"]]
    total = sum(s["weight"] for s in active)
    for source in active:
        size = min(size, source["pairs"] * total // source["weight"])
    return size


def architecture(preset, overrides):
    model = {
        "encoder_layers": preset.encoder,
        "decoder_layers": preset.decoder,
        "hidden_size": preset.width,
        "heads": preset.heads,
    }
    model.update(overrides)
    model.setdefault("feed_forward_size", model["hidden_size"] * 4)
    if model["hidden_size"] % model["heads"] or model["hidden_size"] % 2:
        raise ValueError("hidden_size must be even and divisible by heads.")
    return model


def choose_preset(pairs):
    return next(name for name in reversed(PRESETS) if pairs >= PRESETS[name].minimum)


def compute_dtype(training, device):
    precision = training.get("mixed_precision", False)
    if precision is True:
        precision = "fp16"
    if precision == "fp16" and device != "cuda":
        raise ValueError(
            "FP16 mixed precision requires --device cuda. CPU training supports BF16 or FP32."
        )
    return precision or "fp32"


def resolve(mode, pairs, config, tokens=None, *, preset=None, valid=None):
    """Resolve settings using the smallest compatible preset until the pair count is known."""
    if pairs is not None and pairs < 1:
        raise ValueError("No usable training pairs.")
    demo = mode == "demo"
    model_fields = config.get("model", {})
    if (
        pairs is None
        and not preset
        and "heads" in model_fields
        and "hidden_size" not in model_fields
    ):
        preset = next(
            (k for k, p in PRESETS.items() if p.width % model_fields["heads"] == 0),
            None,
        )
    name = "demo" if demo else preset or choose_preset(pairs or 0)
    spec = DEMO if demo else PRESETS[name]
    model = architecture(spec, model_fields)

    training = {
        "batch_tokens": 256 if demo else 2048,
        "mixed_precision": False,
        "schedule": "none",
        "keep_checkpoints": 10,
        "average_checkpoints": 1,
        "checkpoint_selection": "best",
        "seed": 17,
        "max_length": 256,
        "dropout": 0.0 if demo else 0.1,
        "accumulation": spec.accumulation,
        "vocab_size": spec.vocab_size,
        "early_stopping": spec.patience,
    }
    training.update(config.get("training", {}))
    if training["mixed_precision"] is True:
        training["mixed_precision"] = "fp16"
    if training["schedule"] == "noam":
        training.setdefault("warmup_steps", 4000)
        training.setdefault("learning_rate", 1.0)
    else:
        training.setdefault("learning_rate", 0.003 if demo else 0.0005)
    if training["average_checkpoints"] > training["keep_checkpoints"]:
        raise ValueError(
            "training.average_checkpoints cannot exceed training.keep_checkpoints."
        )
    # Eole's sinusoidal table has 5,000 positions. Reserve room for BOS/EOS.
    if not 3 <= training["max_length"] <= 5000:
        raise ValueError(
            "max_length must be between 3 and 5000 including special tokens."
        )
    if training["batch_tokens"] < training["max_length"]:
        raise ValueError("batch_tokens must cover at least one max_length sequence.")
    precision = config.get("export", {}).get("precision", "float32" if demo else "auto")
    sp = {
        "sample_pairs": SAMPLE_PAIRS,
        "sample_bytes": SAMPLE_BYTES,
        "split_digits": False,
    }
    sp.update(config.get("sentencepiece", {}))
    sp.setdefault("nbest_size", -1 if "alpha" in sp else 0)
    if sp["nbest_size"]:
        sp.setdefault("alpha", 0.1)
    plan = {
        "mode": mode,
        "preset": name,
        "pairs": pairs,
        "model": model,
        "training": training,
        "sentencepiece": sp,
        "export": {"precision": precision},
    }
    if pairs is None:
        return plan
    batch = training["batch_tokens"] * training["accumulation"]
    budget = tokens if tokens is not None else pairs * 24
    steps = min(spec.step_target, math.ceil(budget * spec.passes / batch))
    # Keep at least one nominal pass on corpora larger than the preset target.
    training.setdefault(
        "max_steps", 400 if demo else max(500, math.ceil(budget / batch), steps)
    )
    has_validation = (
        (bool(config.get("validation")) or (not demo and pairs >= 500))
        if valid is None
        else valid
    )
    if not has_validation:
        training["early_stopping"] = 0
    interval = training["max_steps"]
    # Schedule enough candidates for selection independently of early stopping.
    if has_validation or training["average_checkpoints"] > 1:
        interval = max(1, interval // max(10, training["average_checkpoints"]))
    training.setdefault("validation_interval", min(2000, interval))
    return plan
