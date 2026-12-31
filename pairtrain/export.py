"""Export a chosen Eole checkpoint and check the packaged CPU runtime."""

import json
import shutil
import tempfile
import zipfile
from itertools import islice
from pathlib import Path, PurePosixPath

NAMES = {
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "zh": "Chinese",
    "ja": "Japanese",
    "pt": "Portuguese",
}


def package(root, model, corpus, mode):
    src, tgt = corpus.src, corpus.tgt
    metadata = {
        "type": "translate",
        "from_code": src,
        "to_code": tgt,
        "package_version": "0.1.0",
        "from_name": NAMES.get(src, src),
        "to_name": NAMES.get(tgt, tgt),
        "argos_version": "1.11.0",
        "links": [],
    }
    folder = f"{src}-{tgt}-{metadata['package_version']}"
    archive = root / (folder + ".argosmodel")
    with zipfile.ZipFile(
        archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as out:
        out.writestr(
            f"{folder}/metadata.json", json.dumps(metadata, ensure_ascii=False)
        )
        readme = f"# {src} → {tgt}\n\nTrained with Pairtrain in {mode} mode.\n"
        if mode == "demo":
            readme += "\nSmall pipeline test. Unsuitable for production translation.\n"
        out.writestr(f"{folder}/README.md", readme)
        out.write(root / "sentencepiece.model", f"{folder}/sentencepiece.model")
        for file in sorted(model.iterdir()):
            if file.is_file() and (file.name == "model.bin" or file.suffix == ".json"):
                out.write(file, f"{folder}/model/{file.name}")
    return archive


def predict(model, tokenizer, lines, threads):
    import ctranslate2

    translator = ctranslate2.Translator(str(model), device="cpu", intra_threads=threads)
    return _predict(translator, tokenizer, lines)


def _predict(translator, tokenizer, lines):
    tokens = tokenizer.encode(lines, out_type=str)
    results = translator.translate_batch(
        tokens,
        beam_size=4,
        max_batch_size=16,
        replace_unknowns=True,
        length_penalty=0.2,
    )
    return [tokenizer.decode(r.hypotheses[0]).strip() for r in results]


def translate(archive, lines, threads=4):
    """Read only the expected files into a temporary directory, then run on CPU."""
    import sentencepiece as spm

    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        names = z.namelist()
        folders = {name.split("/")[0] for name in names}
        if len(folders) != 1 or len(names) != len(set(names)):
            raise ValueError("Expected one package folder with unique entries.")
        prefix = folders.pop() + "/"
        allowed = {
            "metadata.json",
            "sentencepiece.model",
            "model/model.bin",
            "model/config.json",
            "model/shared_vocabulary.json",
            "model/source_vocabulary.json",
            "model/target_vocabulary.json",
        }
        for name in names:
            if (
                name.startswith("/")
                or ".." in PurePosixPath(name).parts
                or "\\" in name
            ):
                raise ValueError("Invalid archive path.")
            local = name.removeprefix(prefix)
            if local in allowed:
                file = Path(tmp) / local
                file.parent.mkdir(exist_ok=True)
                with z.open(name) as source, file.open("xb") as target:
                    shutil.copyfileobj(source, target)
        metadata = json.loads((Path(tmp) / "metadata.json").read_text(encoding="utf-8"))
        if not metadata.get("from_code") or not metadata.get("to_code"):
            raise ValueError("Package lacks a language direction.")
        tokenizer = spm.SentencePieceProcessor(
            model_file=str(Path(tmp) / "sentencepiece.model")
        )
        return predict(Path(tmp) / "model", tokenizer, lines, threads)


def score(model, tokenizer, samples, threads):
    """Accumulate corpus counts across bounded batches, including large external sets."""
    import ctranslate2
    from sacrebleu.metrics import BLEU, CHRF

    translator = ctranslate2.Translator(str(model), device="cpu", intra_threads=threads)
    metrics = {"bleu": BLEU(), "chrf": CHRF()}
    totals = {}
    with samples.open(encoding="utf-8") as stream:
        rows = (line.rstrip("\n").split("\t") for line in stream)
        while batch := list(islice(rows, 128)):
            src, tgt = zip(*batch)
            hypotheses = _predict(translator, tokenizer, list(src))
            for name, metric in metrics.items():
                # SacreBLEU 2.x computes both corpus metrics from summed
                # segment statistics. Averaging per-batch scores would differ.
                stats = metric._extract_corpus_statistics(hypotheses, [list(tgt)])
                if name in totals:
                    stats.append(totals[name])
                totals[name] = list(map(sum, zip(*stats, strict=True)))
    scores = {}
    for name, metric in metrics.items():
        scores[name] = metric._compute_score_from_stats(totals[name]).score
        scores[name + "_signature"] = str(metric.get_signature())
    return scores


def export(converter, root, plan, tokenizer, corpus, threads):
    def samples(split):
        path = root / f"{split}.tsv"
        return path if path.stat().st_size else None

    valid = samples("valid")
    precision = plan["export"]["precision"]
    options = (
        ["float32", "int8"]
        if precision == "auto" and valid
        else ["float32" if precision == "auto" else precision]
    )
    scores = {}
    for key in options:
        path = root / key
        converter.convert(str(path), quantization=key)
        if valid:
            scores[key] = score(path, tokenizer, valid, threads)
    chosen = options[0]
    if (
        len(options) == 2
        and scores["int8"]["bleu"] >= scores["float32"]["bleu"] - 0.5
        and (root / "int8/model.bin").stat().st_size
        < (root / "float32/model.bin").stat().st_size
    ):
        chosen = "int8"
    result = {"precision": chosen, "validation": scores}
    model = root / chosen
    test = samples("test")
    if test:
        result["test"] = score(model, tokenizer, test, threads)
    archive = package(root, model, corpus, plan["mode"])
    first = next(s["name"] for s in plan["sources"] if s["pairs"])
    with (root / f"{first}.src").open(encoding="utf-8") as stream:
        probe = tokenizer.decode(stream.readline().split())
    if not translate(archive, [probe], threads)[0]:
        raise RuntimeError(
            "The package produced an empty translation on the first training example."
        )
    destination = root / "dist"
    destination.mkdir()
    result["package"] = str(archive.rename(destination / archive.name))
    return result
