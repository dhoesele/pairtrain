"""Fit one tokenizer and materialize the exact text that the trainer reads."""
import hashlib
import random
import sys
import time
import unicodedata
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy

from .cleaning import process_corpus
from .data import MAX_BYTES, RESERVED, training_name
from .settings import PRESETS, choose_preset, resolve

SAMPLE_PAIRS = 100_000
SAMPLE_BYTES = 32 * 1024 * 1024
TOKEN_BATCH_PAIRS = 1024
TOKEN_BATCH_CHARS = 128 * 1024


def _split(a, b, count):
    if count < 500:
        return "train"
    # Assign duplicate pairs together. Target ~1% per holdout, capped in expectation.
    text = unicodedata.normalize("NFC", a + "\t" + b).encode("utf-8")
    n = int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "big")
    bucket = n % max(100, (count + 4999) // 5000)
    return "valid" if bucket == 0 else "test" if bucket == 1 else "train"


def _records(path, count, demo):
    start = last = time.monotonic()
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            index, row, a, b = line.rstrip("\n").split("\t")
            split = "train" if demo else _split(a, b, count)
            yield split, (int(index), int(row)), a, b
            if i % 65536 == 0:
                now = time.monotonic()
                if now - last >= 30:
                    print(f"Read {i:,} of {count:,} aligned pairs ({i / (now - start):,.0f} rows/s)",
                          file=sys.stderr, flush=True)
                    last = now


def _sample(records, seed):
    """Keep sampling the whole corpus even if long lines force a smaller reservoir."""
    randomizer = random.Random(seed)
    capacity = SAMPLE_PAIRS
    sample = []
    total = size = 0

    def cost(pair):
        return sys.getsizeof(pair[0]) + sys.getsizeof(pair[1])

    for split, _, a, b in records:
        if split != "train":
            continue
        total += 1
        if total <= capacity:
            sample.append((a, b))
        else:
            index = randomizer.randrange(total)
            if index >= capacity:
                continue
            size -= cost(sample[index])
            sample[index] = (a, b)
        size += cost((a, b))
        while size > SAMPLE_BYTES and len(sample) > 1:
            capacity = len(sample) // 2
            sample = randomizer.sample(sample, capacity)
            size = sum(map(cost, sample))
    if not sample:
        raise ValueError("No training pairs after splitting.")
    return sample


def fit_tokenizer(spm, records, directory, settings, threads):
    sample = _sample(records, settings["seed"])
    path = directory / "sentencepiece.model"
    # Compatibility characters can expand to several different letters.
    normalizer = spm.SentencePieceNormalizer(rule_name="nmt_nfkc")
    characters = set()
    for pair in sample:
        for text in pair:
            characters.update(normalizer.normalize(text))
    with path.open("wb") as stream:
        spm.SentencePieceTrainer.train(
            sentence_iterator=(text for pair in sample for text in pair),
            model_writer=stream, model_type="unigram", character_coverage=1.0,
            vocab_size=max(settings["vocab_size"], len(characters) + 32),
            hard_vocab_limit=False, max_sentence_length=MAX_BYTES,
            num_threads=threads, shuffle_input_sentence=False, minloglevel=2,
        )
    tokenizer = spm.SentencePieceProcessor(model_file=str(path))
    with (directory / "vocab.txt").open("w", encoding="utf-8") as out:
        for i in range(tokenizer.get_piece_size()):
            if tokenizer.is_control(i) or tokenizer.is_unknown(i):
                continue
            piece = tokenizer.id_to_piece(i)
            if RESERVED.fullmatch(piece) or any(c.isspace() for c in piece):
                raise ValueError(f"Invalid vocabulary piece {piece!r}.")
            out.write(piece + "\n")
    return tokenizer


def _token_batches(records):
    """Bound the number of strings and potential pieces in a native encode call."""
    batch = []
    size = 0
    for record in records:
        length = len(record[2]) + len(record[3])
        if batch and (len(batch) == TOKEN_BATCH_PAIRS or size + length > TOKEN_BATCH_CHARS):
            yield batch
            batch, size = [], 0
        batch.append(record)
        size += length
    if batch:
        yield batch


def _encoded(records, tokenizer, pool):
    threads = pool.num_threads() if pool else 1
    for batch in _token_batches(records):
        texts = [text for _, _, a, b in batch for text in (a, b)]
        try:
            ids = tokenizer.encode(texts, out_type=int, num_threads=threads, thread_pool=pool)
        except (ValueError, RuntimeError):
            # Isolate a failing sentence without rejecting its entire batch.
            ids = []
            for text in texts:
                try:
                    ids.append(tokenizer.encode(text, out_type=int))
                except (ValueError, RuntimeError) as error:
                    ids.append(type(error).__name__)
        yield from zip(batch, ids[::2], ids[1::2], strict=True)


def tokenize(records, tokenizer, directory, report, max_length, pool=None):
    stats = Counter()
    # Avoid calling into SentencePiece once per piece on very large corpora.
    pieces = [tokenizer.id_to_piece(i) for i in range(tokenizer.get_piece_size())]
    controls = {i for i in range(len(pieces)) if tokenizer.is_control(i)}
    unknown = tokenizer.unk_id()
    with ExitStack() as stack:
        # Training rows arrive in source order. Keep just one pair of training files open.
        training = stack.enter_context(ExitStack())
        active = None
        writers = {
            (split, side): stack.enter_context((directory / f"{split}.{side}").open("w", encoding="utf-8"))
            for split in ("valid", "test") for side in ("src", "tgt")
        }
        holdouts = {
            split: stack.enter_context((directory / f"{split}.tsv").open("w", encoding="utf-8"))
            for split in ("valid", "test")
        }
        for (split, location, a, b), source, target in _encoded(records, tokenizer, pool):
            index, row = location if isinstance(location, tuple) else (0, location)
            origin = report.sources[index] if report.sources else None
            # Truncate any previous pass even if the refitted tokenizer rejects every row here.
            if split == "train" and active != index:
                training.close()
                active = index
                for side in ("src", "tgt"):
                    path = directory / f"{training_name(index)}.{side}"
                    writers[split, side] = training.enter_context(path.open("w", encoding="utf-8"))
            pair = []
            unknown_count = 0
            for side, ids in (("source", source), ("target", target)):
                if isinstance(ids, str):
                    report.reject(row, "tokenization", side, ids, source_index=index)
                    break
                if not ids or len(ids) + 2 > max_length:
                    detail = f"{len(ids)} pieces + 2 special tokens > {max_length}" if ids else "no pieces"
                    report.reject(row, "token_length", side, detail, source_index=index)
                    break
                if not controls.isdisjoint(ids):
                    report.reject(row, "reserved_token", side, source_index=index)
                    break
                unknown_count += ids.count(unknown)
                pair.append([pieces[i] for i in ids])
            if len(pair) != 2:
                report.kept -= 1
                if origin:
                    origin.kept -= 1
                continue
            for side, tokens in zip(("src", "tgt"), pair):
                writers[split, side].write(" ".join(tokens) + "\n")
            if split != "train" and stats[split] < 5000:
                holdouts[split].write(a + "\t" + b + "\n")
            stats[split] += 1
            if origin:
                origin.splits[split] += 1
            stats["unknown_pieces"] += unknown_count
            stats["total_pieces"] += len(pair[0]) + len(pair[1])
            length = max(map(len, pair)) + 2
            if split != "test":
                stats["longest_sequence"] = max(stats["longest_sequence"], length)
            if split == "train":
                stats["training_tokens"] += length
    return stats


def prepare(corpora, filters, report, args, config, directory, spm):
    demo = args.mode == "demo"
    raw = directory / "aligned.tsv"
    process_corpus(corpora, filters, report, aligned=raw, demo=demo,
                   threads=args.threads, max_rows=args.max_rows)
    if report.reasons and not args.clean:
        raise ValueError("Input validation failed. Fix the rows or use --clean.")
    count = report.kept
    preset = args.preset or choose_preset(count)
    while True:
        settings = resolve(args.mode, count, config, preset=preset)["training"]
        print(f"Fitting shared tokenizer on training data ({settings['vocab_size']:,} piece target)",
              file=sys.stderr)
        tokenizer = fit_tokenizer(spm, _records(raw, count, demo), directory, settings, args.threads)
        print("Checking token lengths and writing aligned pieces", file=sys.stderr)
        # A smaller preset may require another pass. Keep the text audit intact until the last pass.
        checked = deepcopy(report)
        stats = tokenize(_records(raw, count, demo), tokenizer, directory, checked, settings["max_length"],
                         pool=spm.ThreadPool(args.threads) if args.threads > 1 else None)
        # A holdout or rejected sequences can move Auto below a tier boundary.
        # Refit with the smaller preset's vocabulary and count each rejection once.
        if (demo or args.preset or not stats["train"] or stats["train"] >= PRESETS[preset].minimum
                or (checked.reasons and not args.clean)):
            break
        preset = choose_preset(stats["train"])
    vars(report).update(vars(checked))
    raw.unlink()
    if report.reasons and not args.clean:
        raise ValueError("Token validation failed. Fix the rows or use --clean.")
    plan = resolve(args.mode, stats["train"], config, tokens=stats["training_tokens"],
                   preset=preset, valid=bool(stats["valid"]))
    plan["counts"] = dict(stats)
    plan["sources"] = report.training_sources(tokenized=True)
    plan["unknown_piece_rate"] = stats["unknown_pieces"] / stats["total_pieces"]
    plan["pieces"] = tokenizer.get_piece_size()
    return plan, tokenizer
