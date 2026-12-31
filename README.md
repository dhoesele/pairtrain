# Pairtrain

Pairtrain trains a translation model from local sentence pairs and exports a
`.argosmodel` package for [Argos Translate](https://github.com/argosopentech/argos-translate).
Each run trains one direction. For English → German, put an English sentence on
each line of `train.en` and its German translation on the same line of `train.de`.

Pairtrain uses [Eole](https://github.com/eole-nlp/eole) for training, SentencePiece
for tokenization and CTranslate2 for inference. It runs on CPU by default.

## Try it on CPU

From the repository root on Linux, create a Python 3.14 environment with
[uv](https://docs.astral.sh/uv/) and install the training dependencies.

```sh
uv venv --python 3.14
. .venv/bin/activate
uv pip install --torch-backend=cpu -e '.[train]'
```

Train on the 16 included pairs and translate a sentence from the sample.

```sh
pairtrain train examples/tiny.en examples/tiny.de --mode demo --run runs/demo
pairtrain translate runs/demo/dist/en-de-0.1.0.argosmodel "The key is blue."
```

You should see `Der Schlüssel ist blau.` The model has seen this sentence
during training. The demo checks the export and translation workflow.
Use held-out sentences to measure translation quality.

Each run needs a new directory. Omit `--run` to create one automatically under
`runs/`. The final JSON report gives the archive path in `package`.

## Check your data

With Python 3.11 or later, `check` and `clean` need no third-party packages.
If you haven't installed the CLI, use `python -m pairtrain` in place of
`pairtrain` from the repository root.

```sh
python -m pairtrain check examples/tiny.en examples/tiny.de
```

Put your UTF-8 files in `data/` (ignored by Git) or keep them outside the
repository. All three input formats work with `check`, `clean` and `train`.

| Input | Example |
|---|---|
| Two aligned files, source first | `pairtrain check data/train.en data/train.de` |
| Two-column TSV without a header | `pairtrain check --pairs data/pairs.tsv.gz --from en --to de` |
| ZIP with one matching pair, e.g. `train.en` and `train.de` | `pairtrain check data/corpus.zip --from en --to de` |

For two files, Pairtrain infers the language codes from their suffixes.
Use `--from` and `--to` for other filenames. TSV and ZIP inputs need both
language codes, either on the command line or in the TOML file below.
Text and TSV files can be compressed with gzip, bzip2 or xz.

`check` reports counts by reason and up to 12 examples with original row
numbers. It exits with `0` for clean input, `1` for rejected rows or no usable
pairs, and `2` for a fatal error. Unequal line counts are fatal even when
cleaning. Pairtrain leaves the input files unchanged.

## Train on your data

Preview the run with `--plan-only`, then remove that flag to train. Use
`--clean` to skip rejected pairs. Without it, a rejected pair stops the run
before training begins.

```sh
pairtrain train data/train.en data/train.de --clean --plan-only
pairtrain train data/train.en data/train.de --clean
```

`--plan-only` checks the text and estimates memory and steps. Training also
fits the tokenizer and checks token lengths, so the final counts can change.
Pairtrain picks a model size automatically. Use `--preset tiny` to pin a size,
or see the [training guide](docs/training.md) for filters, larger datasets,
custom settings and GPU requirements.

**Keep run directories private.** They contain training text and checkpoints.
The exported package is in the run's `dist/` directory.
Use `pairtrain translate` with trusted packages, one sentence per argument.

### Run a benchmark and resume training

The [benchmark example](examples/benchmark.toml) uses the 16 training pairs
and a separate eight-pair validation set. It warms up the Noam schedule for
24 updates, saves every 20 updates and averages the three checkpoints with
the lowest validation perplexity. Try it on CPU, then extend the run.

```sh
pairtrain train --config examples/benchmark.toml --run runs/benchmark
pairtrain train --resume runs/benchmark --max-steps 240 --run runs/extended
```

For an interrupted run, omit `--max-steps` to continue to the original target.
Pairtrain keeps the last **10** checkpoints by default. It reuses the saved
tokenizer, prepared data and optimizer in a new run directory. Keep the whole
original run for [recovery](docs/training.md#recover-a-run).

On a supported GPU, add `--device cuda --mixed-precision fp16` or
`--device cuda --mixed-precision bf16` to the first command. The
[training guide](docs/training.md#benchmark-settings) covers training precision,
warmup, SentencePiece sampling, digit splitting and checkpoint selection.

### Train on several datasets

Put the paths in one TOML file. Each `[[sources]]` table adds a dataset for
the same translation direction. Pairtrain resolves relative paths from the
directory containing the TOML file.

```toml
[data]
from = "en"
to = "de"

[[sources]]
source = "general.en"
target = "general.de"
weight = 1

[[sources]]
pairs = "technical.tsv.gz"
weight = 3
```

With these weights, training targets three technical examples for every
general example. Each weight defaults to 1. You can also use `zip = "corpus.zip"`
in its own `[[sources]]` table.

Try the [included example](examples/weighted.toml) with the same 1-to-3 ratio.
Its 24 pairs are enough to test the workflow. Use a larger corpus for real translations.

```sh
pairtrain check --config examples/weighted.toml
pairtrain train --config examples/weighted.toml --mode demo --clean
```

For your own data, save your configuration under `data/` and preview the mix.

```sh
pairtrain train --config data/en-de.toml --clean --deduplicate --plan-only
pairtrain train --config data/en-de.toml --clean --deduplicate
```

`--deduplicate` keeps the first matching pair across all sources. See the
[training guide](docs/training.md#source-weights) for sampling, row limits and
how to combine data paths with model settings.

### Reuse cleaned pairs

To save a cleaned copy for several runs, preview your filters with `check`
and apply them with `clean`. This example collapses whitespace before removing
duplicates and writes `train.en`, `train.de` and `report.json` to a new directory.

```sh
pairtrain check data/train.en data/train.de --normalize-whitespace --deduplicate
pairtrain clean data/train.en data/train.de --normalize-whitespace --deduplicate \
  --out cleaned/en-de
```

Train on the two files in `cleaned/en-de/`, or pass the same filters to
`train --clean` to apply them in a single run.

## Development

```sh
python -m unittest discover -s tests -v
```

The `train` extra enables the CPU training and export tests. If an Argos
Translate checkout is on `PYTHONPATH`, the demo test also checks its package
loader and tokenizer against Pairtrain's translations.

Pairtrain is an independent [MIT-licensed](LICENSE) project.
It is not affiliated with Argos Translate or endorsed by it.
