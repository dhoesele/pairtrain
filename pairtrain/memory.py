"""Conservative admission checks for Pairtrain's Eole Transformer."""

import gc

from .hardware import training_gpu
from .settings import SAMPLE_BYTES, bucket_size, compute_dtype

MIB = 1024**2
RESERVE_PERCENT = 15


def parameters(model, pieces):
    """Tied embeddings, bias-free projections, layer norms and output bias."""
    width = model["hidden_size"]
    ff = 2 * width * model["feed_forward_size"]
    attention = 4 * width * width
    encoder = model["encoder_layers"] * (attention + ff + 4 * width)
    decoder = model["decoder_layers"] * (2 * attention + ff + 6 * width)
    # SentencePiece's three special tokens are replaced by four Eole specials.
    return encoder + decoder + 4 * width + (pieces + 1) * (width + 1)


def _costs(plan, device):
    m, t = plan["model"], plan["training"]
    enc, dec = m["encoder_layers"], m["decoder_layers"]
    width, ff = m["hidden_size"], m["feed_forward_size"]
    length, tokens = t["max_length"], t["batch_tokens"]
    pieces = plan.get("pieces", t["vocab_size"])
    count = parameters(m, pieces)
    # Round up to full-length sequences to match the GPU trial.
    padded = ((tokens + length - 1) // length) * length
    # Allow for residuals, Q/K/V, normalization and feed-forward intermediates,
    # three attention matrices per head, and encoder-decoder cross attention.
    saved = enc * (12 * width + 2 * ff) + dec * (18 * width + 2 * ff)
    attention = 3 * m["heads"] * length * (enc + 2 * dec)
    training = {
        "weights, gradients and AdamW moments": count * 16,
        "optimizer workspace": count * 4,
        "position tables": 2 * 5000 * width * 4,
        "layer activations": 4 * padded * saved,
        "attention": 4 * padded * attention,
        "logits and loss": 3 * 4 * padded * (pieces + 1),
        "queued batches": 32 * padded * (t["accumulation"] + 1),
    }
    if t["mixed_precision"]:
        # Autocast retains FP32 weights, gradients and optimizer state. Keep
        # the upper bound for activations and allow cached low-precision weights.
        training["autocast weight cache"] = count * 2
    # Budget 128 bytes per Python token and 2 KiB per example in the active bucket.
    bucket = bucket_size(plan)
    example_bytes = 2048 + 2 * length * 128
    host = {
        "data bucket": bucket * example_bytes,
        "host workspace": 256 * MIB + plan.get("threads", 4) * 16 * MIB,
    }
    # The training iterator still owns its bucket while validation runs.
    if "counts" not in plan and plan["sentencepiece"]["sample_bytes"] > SAMPLE_BYTES:
        host["expanded tokenizer sample"] = (
            plan["sentencepiece"]["sample_bytes"] - SAMPLE_BYTES
        )
    valid = plan.get("counts", {}).get(
        "valid", plan.get("validation", {}).get("kept", 0)
    )
    if (
        not valid
        and "counts" not in plan
        and plan["mode"] != "demo"
        and (plan["pairs"] or 0) >= 500
    ):
        valid = (plan["pairs"] + 99) // 100
    if valid:
        host["validation bucket"] = min(bucket, valid) * example_bytes
    if device == "cpu":
        # Native allocators can retain buffers as batch shapes change.
        host["CPU allocator allowance (10% of training tensors)"] = (
            sum(training.values()) // 10
        )
        return count, {"RAM": {**host, **training}}
    host["host model and checkpoint staging"] = count * 16
    training["GPU workspace"] = 128 * MIB
    return count, {"RAM": host, "VRAM": training}


def _budget(parts, available, peak=0):
    budget = available * (100 - RESERVE_PERCENT) // 100
    estimate = sum(parts.values())
    required = max(estimate, peak)
    return {
        "components_bytes": parts,
        "estimate_bytes": estimate,
        "peak_bytes": peak,
        "required_bytes": required,
        "available_bytes": available,
        "reserve_bytes": available - budget,
        "budget_bytes": budget,
        "shortfall_bytes": max(0, required - budget),
        "fits": required <= budget,
    }


def _mib(value):
    return f"{value / MIB:,.2f} MiB"


def calculation(plan):
    """Use exactly the numbers and units that determined admission."""
    t = plan["training"]
    m = plan["model"]
    system = plan["system"]
    name = (
        plan["preset"]
        if plan["mode"] != "custom"
        else f"custom based on {plan['preset']}"
    )
    lines = [
        (
            f"{name} on {plan['device']}, {m['encoder_layers']} encoder and "
            f"{m['decoder_layers']} decoder layers, width {m['hidden_size']:,}, "
            f"{plan['parameters']:,} parameters"
        ),
        (
            f"{t['batch_tokens']:,} tokens per batch, length limit {t['max_length']:,}, "
            f"accumulation {t['accumulation']}, {plan.get('pieces', t['vocab_size']):,} pieces"
        ),
        (
            "FP32 training state = 4 bytes × (weights + gradients + 2 AdamW moments) "
            f"× {plan['parameters']:,} parameters"
        ),
    ]
    if plan["pairs"] is None:
        lines.insert(
            0,
            "Pre-scan estimate using the target vocabulary and excluding the data bucket.",
        )
    for resource, cost in plan["memory"].items():
        if resource == "RAM":
            ram = system["ram"]
            lines.append(
                f"RAM on host = {_mib(ram['total_bytes'])} total, "
                f"{_mib(ram['available_bytes'])} available"
            )
            if ram["usable_bytes"] < ram["available_bytes"]:
                lines.append(
                    f"RAM remaining under the process memory limit = {_mib(ram['usable_bytes'])}"
                )
        else:
            gpu = training_gpu(system)
            lines.append(
                f"VRAM on GPU 0 ({gpu['name']}) = {_mib(gpu['total_bytes'])} total"
            )
        for key, size in cost["components_bytes"].items():
            lines.append(f"  + {_mib(size):>16}  {key}")
        lines.append(f"{resource} estimate = {_mib(cost['estimate_bytes'])}")
        if cost["peak_bytes"]:
            lines.append(
                f"{resource} required = max(estimate, measured peak {_mib(cost['peak_bytes'])}) "
                f"= {_mib(cost['required_bytes'])}"
            )
        lines.append(
            f"{resource} budget = {_mib(cost['available_bytes'])} available - "
            f"{_mib(cost['reserve_bytes'])} ({RESERVE_PERCENT}% safety margin) "
            f"= {_mib(cost['budget_bytes'])}"
        )
        if not cost["fits"]:
            unit = "byte" if cost["shortfall_bytes"] == 1 else "bytes"
            lines.append(
                f"{resource} shortfall = {_mib(cost['required_bytes'])} required - "
                f"{_mib(cost['budget_bytes'])} budget = {_mib(cost['shortfall_bytes'])} "
                f"({cost['shortfall_bytes']:,} {unit})"
            )
    return "\n".join(lines)


def check_memory(plan, system, device, peak=0):
    """Fail closed before constructing a trainer. No device or preset substitutions."""
    if plan.get("resume", {}).get("export_only"):
        # No resident optimizer, gradients or training activations. Allow for
        # FP32 weights, the converter, serialization and the CPU translation probe.
        count = parameters(plan["model"], plan["pieces"])
        positions = 2 * 5000 * plan["model"]["hidden_size"]
        parts = {
            "model conversion and inference": 16 * (count + positions),
            "host workspace": 256 * MIB + plan["threads"] * 16 * MIB,
        }
        cost = _budget(parts, system["ram"]["usable_bytes"])
        plan.update(system=system, parameters=count, memory={"RAM": cost})
        if not cost["fits"]:
            plan["admitted"] = False
            raise ValueError(
                f"Insufficient RAM for export. Required {_mib(cost['required_bytes'])}, "
                f"budget {_mib(cost['budget_bytes'])}."
            )
        return
    compute_dtype(plan["training"], device)
    count, costs = _costs(plan, device)
    available = {"RAM": system["ram"]["usable_bytes"]}
    if device == "cuda":
        available["VRAM"] = training_gpu(system)["free_bytes"]
    memory = {
        kind: _budget(parts, available[kind], peak if kind == "VRAM" else 0)
        for kind, parts in costs.items()
    }
    plan.update(system=system, device=device, parameters=count, memory=memory)
    failed = [name for name, cost in memory.items() if not cost["fits"]]
    if failed:
        plan["admitted"] = False
        raise ValueError(
            f"Training refused. Insufficient {' and '.join(failed)}.\n{calculation(plan)}\n"
            "Free memory, reduce the model size or lower training.batch_tokens."
        )


def is_cuda_oom(error, cuda):
    return (
        isinstance(error, cuda.OutOfMemoryError)
        or "cuda out of memory" in str(error).lower()
    )


def measure_cuda(plan, cuda, probe):
    """Trial only a plan that passed both RAM and VRAM estimates."""
    cuda.empty_cache()
    cuda.reset_peak_memory_stats(0)
    try:
        probe()
        cuda.synchronize(0)
        free, _ = cuda.mem_get_info(0)
        used = plan["memory"]["VRAM"]["available_bytes"] - free
        return max(cuda.max_memory_reserved(0), used)
    except RuntimeError as error:
        if not is_cuda_oom(error, cuda):
            raise
        raise ValueError(
            f"Training refused. CUDA ran out of VRAM during the disposable trial.\n"
            f"{calculation(plan)}\nPeak reserved before failure "
            f"{_mib(cuda.max_memory_reserved(0))}. {error}\n"
            "Choose a smaller --preset or reduce training.batch_tokens."
        ) from error
    finally:
        gc.collect()
        cuda.empty_cache()
