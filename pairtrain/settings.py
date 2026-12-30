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
    "tiny":   Preset(0,           4, 4,  256,  4,  4096, 1, 12,  30_000, 5),
    "small":  Preset(1_000_000,   6, 6,  512,  8,  8192, 2,  6, 100_000, 5),
    "normal": Preset(10_000_000,  8, 6,  768, 12, 12288, 4,  4, 200_000, 0),
    "large":  Preset(100_000_000, 12, 8, 1024, 16, 16384, 8,  2, 400_000, 0),
}
DEMO = Preset(0, 1, 1, 64, 2, 512, 1, 1, 400, 0)
TIERS = tuple(p[:5] for p in PRESETS.values())
FIELDS = {
    "model": {"encoder_layers", "decoder_layers", "hidden_size", "heads", "feed_forward_size"},
    "training": {"batch_tokens", "learning_rate", "max_steps", "validation_interval",
                 "seed", "max_length", "vocab_size", "dropout", "accumulation", "early_stopping"},
    "export": {"precision"},
}


def _validate_sources(sources):
    if not isinstance(sources, list) or not sources:
        raise ValueError("Provide at least one [[sources]] table.")
    for index, entry in enumerate(sources, 1):
        label = f"sources[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{label} must be a [[sources]] table.")
        keys = entry.keys() - {"weight"}
        unknown = keys - {"source", "target", "pairs", "zip"}
        if unknown:
            raise ValueError(f"Unknown key: {label}.{min(unknown)}")
        if keys not in ({"source", "target"}, {"pairs"}, {"zip"}):
            raise ValueError(f"{label}: specify one input (source and target, pairs, or zip).")
        for key in keys:
            path = entry[key]
            if not isinstance(path, str) or not path.strip() or "\0" in path or "://" in path:
                raise ValueError(f"{label}.{key} must be a nonempty local file path.")
        if "zip" in entry and Path(entry["zip"]).suffix.lower() != ".zip":
            raise ValueError(f"{label}.zip must name a .zip file.")
        weight = entry.get("weight", 1)
        if type(weight) is not int or weight < 1:
            raise ValueError(f"{label}.weight must be a positive integer.")


def overrides(path):
    if not path:
        return {}
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    for section, fields in values.items():
        if section == "sources":
            _validate_sources(fields)
            continue
        if section == "data":
            if (not isinstance(fields, dict) or set(fields) != {"from", "to"}
                    or not all(isinstance(code, str) and LANG.fullmatch(code) for code in fields.values())
                    or fields["from"].lower() == fields["to"].lower()):
                raise ValueError("[data] requires exactly two distinct language codes, from and to.")
            continue
        if section not in FIELDS or not isinstance(fields, dict):
            raise ValueError(f"Unknown configuration section: {section}")
        for key, value in fields.items():
            name = f"{section}.{key}"
            if key not in FIELDS[section]:
                raise ValueError(f"Unknown key: {name}")
            if key == "precision":
                valid = value in ("float32", "int8")
            elif key == "early_stopping":
                valid = type(value) is int and value >= 0
            elif key in ("learning_rate", "dropout"):
                valid = type(value) in (float, int) and math.isfinite(value)
                valid = valid and (0 <= value < 1 if key == "dropout" else value > 0)
            else:
                valid = type(value) is int and value > 0
            if not valid:
                raise ValueError(f"Invalid value for {name}: {value!r}")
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
        raise ValueError("Use either [[sources]] or command-line files/--pairs, not both.")

    base = path.absolute().parent
    corpora = []
    for index, entry in enumerate(config["sources"], 1):
        try:
            paths = [base / Path(entry[key]).expanduser() for key in ("source", "target", "zip")
                     if key in entry]
            tsv = base / Path(entry["pairs"]).expanduser() if "pairs" in entry else None
            corpus = Corpus.resolve(paths, tsv, src, tgt, weight=entry.get("weight", 1))
            if corpora and (corpus.src, corpus.tgt) != (corpora[0].src, corpora[0].tgt):
                raise ValueError("All sources must use the same language direction.")
            corpora.append(corpus)
        except DATA_ERRORS as exc:
            raise ValueError(f"sources[{index}]: {exc}") from exc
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
    model = dict(encoder_layers=preset.encoder, decoder_layers=preset.decoder,
                 hidden_size=preset.width, heads=preset.heads)
    model.update(overrides)
    model.setdefault("feed_forward_size", model["hidden_size"] * 4)
    if model["hidden_size"] % model["heads"] or model["hidden_size"] % 2:
        raise ValueError("hidden_size must be even and divisible by heads.")
    return model


def choose_preset(pairs):
    return next(name for name in reversed(PRESETS) if pairs >= PRESETS[name].minimum)


def resolve(mode, pairs, config, tokens=None, *, preset=None, valid=None):
    """Resolve settings using the smallest compatible preset until the pair count is known."""
    if pairs is not None and pairs < 1:
        raise ValueError("No usable training pairs.")
    demo = mode == "demo"
    model_fields = config.get("model", {})
    if pairs is None and not preset and "heads" in model_fields and "hidden_size" not in model_fields:
        preset = next((k for k, p in PRESETS.items() if p.width % model_fields["heads"] == 0), None)
    name = "demo" if demo else preset or choose_preset(pairs or 0)
    spec = DEMO if demo else PRESETS[name]
    model = architecture(spec, model_fields)

    training = dict(batch_tokens=256 if demo else 2048,
                    learning_rate=0.003 if demo else 0.0005,
                    seed=17, max_length=256, dropout=0.0 if demo else 0.1,
                    accumulation=spec.accumulation, vocab_size=spec.vocab_size,
                    early_stopping=spec.patience)
    training.update(config.get("training", {}))
    # Eole's sinusoidal table has 5,000 positions. Reserve room for BOS/EOS.
    if not 3 <= training["max_length"] <= 5000:
        raise ValueError("max_length must be between 3 and 5000 including special tokens.")
    if training["batch_tokens"] < training["max_length"]:
        raise ValueError("batch_tokens must cover at least one max_length sequence.")
    precision = config.get("export", {}).get("precision", "float32" if demo else "auto")
    plan = dict(mode=mode, preset=name, pairs=pairs, model=model, training=training,
                export=dict(precision=precision))
    if pairs is None:
        return plan
    batch = training["batch_tokens"] * training["accumulation"]
    budget = tokens if tokens is not None else pairs * 24
    steps = min(spec.step_target, math.ceil(budget * spec.passes / batch))
    # Keep at least one nominal pass on corpora larger than the preset target.
    training.setdefault("max_steps", 400 if demo else max(500, math.ceil(budget / batch), steps))
    has_validation = pairs >= 500 if valid is None else valid
    if not has_validation:
        training["early_stopping"] = 0
    interval = training["max_steps"]
    if training["early_stopping"]:
        interval = max(1, interval // 10)
    training.setdefault("validation_interval", min(2000, interval))
    return plan
