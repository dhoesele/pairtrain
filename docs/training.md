# Training guide

Start with the [CPU demo](../README.md#try-it-on-cpu) to check the installation.

## Source weights

Use the same TOML file with `check`, `clean` and `train`. This example combines
three local datasets and sets a training step limit. Save it as `data/en-de.toml`
with the input files in `data/`.

```toml
[data]
from = "en"
to = "de"

[[sources]]
source = "general.en"
target = "general.de"
weight = 5

[[sources]]
pairs = "technical.tsv.gz"
weight = 2

[[sources]]
zip = "books.zip"

[training]
max_steps = 30000
```

```sh
pairtrain check --config data/en-de.toml --deduplicate
pairtrain train --config data/en-de.toml --clean --deduplicate --plan-only
pairtrain train --config data/en-de.toml --clean --deduplicate
```

Each `[[sources]]` table takes one of the three input forms above. Use
absolute paths or paths relative to the TOML file. When the file lists
sources, leave positional filenames and `--pairs` off the command line.
All inputs must have the same direction. Set it in `[data]` or use
`--from` and `--to`. If both are given they must agree. For aligned text
files alone, Pairtrain can infer a common direction from their suffixes.

**Weights control how often the trainer draws from each source.** Use
positive integers. The default weight is 1, so the example targets five
general pairs, two technical pairs and one book pair per eight draws. Equal
weights give sources equal shares even if their file sizes differ. Each
source restarts independently as it runs out. Short runs, batching and
repeated source sentences can affect the realized ratio.

Pairtrain reads the files in list order and checks alignment separately for
each source. `--max-rows` and demo limits apply across the whole list.
`--deduplicate` keeps the first occurrence across sources. The report
includes counts and filenames for each source. In rejection examples,
`source_index` starts at 1 and `row` counts from the start of that source.

`--plan-only` shows the estimated pair count, weight and sampling share in
`plan.sources`. During a run, `plan.json` records these values after splitting
and token checks. Sources with no remaining training pairs get zero share.
The run needs at least one usable training pair. Model sizing and step
estimates count each retained training pair once. The tokenizer sample,
validation and test sets also use the original counts.

`clean --config data/en-de.toml --out cleaned/en-de` writes one combined
pair of files in input order. To keep the sampling weights during training,
run `train --config data/en-de.toml --clean` on the original sources.

## Filtering sentence pairs

Pairtrain reads the two sides together and rejects a whole pair if either side
fails. It checks for malformed UTF-8, empty text, control characters, Unicode
noncharacters, reserved tokens such as `<unk>` and lines over 64 KiB. For TSV,
the limit applies to the whole row. A TSV row must have exactly two fields.

Preview optional filters with `check`. The same flags work with `clean` and
`train --clean`.

| Option | Effect |
|---|---|
| `--normalize-whitespace` | Trim each side and collapse runs of whitespace to a single space. |
| `--deduplicate` | Keep the first occurrence of each exact pair after any whitespace normalization. |
| `--characters normal` | Allow Unicode letters, marks, numbers, punctuation, space separators, currency and math symbols, and the ZWJ and ZWNJ joiners. |
| `--allow-src '°©'` or `--allow-tgt '°©'` | Allow extra symbols on one side with `--characters normal`. |
| `--max-length-diff-pct 30` | Reject pairs where the shorter side is less than 70% of the longer side. |

The length filter counts non-whitespace Unicode code points after NFC
normalization. A 70-character sentence paired with 100 characters passes a
30% limit. A 69-character sentence fails. Check a sample first, since length
ratios vary between languages.

## Large datasets

Use `--max-rows` to try a small part of a corpus. This example trains German →
English on up to 100,000 input rows, with a limit of 2,000 updates and a
validation interval of 200 updates.

```sh
pairtrain train data/train.de data/train.en --max-rows 100000 --clean \
  --normalize-whitespace --characters normal --allow-src '°©' --allow-tgt '°©' \
  --max-length-diff-pct 40 --preset tiny --mode custom --config examples/smoke.toml
```

The row limit applies **before filtering**. The report sets `limited` when
the scan reaches the cap. No later rows are checked. Demo mode stops at
10,000 input rows or 2,048 accepted text pairs, whichever comes first.

Pairtrain streams input in batches. `--threads` controls cleaning workers
and CPU training threads (default 4). Use `--threads 1` for a serial scan.
Training needs disk space for aligned text, tokenized splits and checkpoints.
Deduplication adds a temporary SQLite index on the output filesystem. For
`check` and `--plan-only`, set `TMPDIR` to choose where to store the index.

## Model size and training time

The default `auto` mode selects a preset from the number of training pairs
left after filtering, splitting and tokenization. Use `--preset` to choose
one explicitly. The separate `--mode demo` uses a fixed one-layer encoder and
decoder, 400 updates and FP32 export.

| Preset | Training pairs | Encoder / decoder layers | Width / heads | Vocabulary target | Target steps |
|---|---:|---:|---:|---:|---:|
| `tiny` | < 1 million | 4 / 4 | 256 / 4 | 4,096 | 30,000 |
| `small` | 1 million to < 10 million | 6 / 6 | 512 / 8 | 8,192 | 100,000 |
| `normal` | 10 million to < 100 million | 8 / 6 | 768 / 12 | 12,288 | 200,000 |
| `large` | 100 million or more | 12 / 8 | 1,024 / 16 | 16,384 | 400,000 |

Each microbatch has a 2,048-token budget. From Tiny to Large, the presets
accumulate 1, 2, 4 or 8 microbatches per update and aim for 12, 6, 4 or 2
passes through the training data. Pairtrain estimates one pass from the
longer side of each pair plus two special tokens. It limits the schedule
to the target steps, with a minimum of 500 steps or one estimated pass,
whichever is larger.

### Custom settings

With `--config`, Pairtrain selects custom mode when the file contains model,
training or export overrides. You can also specify `--mode custom` explicitly.
A file with only data settings uses automatic sizing by default and works
with `--mode demo`. Demo mode has fixed settings.

Model settings can share a file with `[[sources]]` or be used with CLI input paths. This
example uses [custom.toml](../examples/custom.toml) to reduce Tiny's decoder
to three layers and export an INT8 model. Omitted settings keep their defaults.

```sh
pairtrain train data/train.en data/train.de --clean --preset tiny \
  --mode custom --config examples/custom.toml
```

| TOML section | Supported keys |
|---|---|
| `[model]` | `encoder_layers`, `decoder_layers`, `hidden_size`, `heads`, `feed_forward_size` |
| `[training]` | `batch_tokens`, `accumulation`, `max_length`, `vocab_size`, `learning_rate`, `dropout`, `seed`, `max_steps`, `validation_interval`, `early_stopping` |
| `[export]` | `precision` (`"float32"` or `"int8"`) |

`hidden_size` must be even and divisible by `heads`. Set `max_length` between
3 and 5,000 and `batch_tokens` at least as high. Setting `max_steps` overrides
the calculated schedule.

## Validation and export

In auto and custom modes, Pairtrain sets aside validation and test data
when at least 500 pairs pass the text checks. A hash of each pair keeps
duplicates in the same split. Each holdout targets roughly 1% of the pairs,
up to about 5,000. Smaller datasets and demo runs use all pairs for training.

Pairtrain fits a shared SentencePiece tokenizer on a training sample of up
to 100,000 pairs and 32 MiB of text in memory. It checks every retained
pair against the fitted tokenizer before training. The default length limit
is 256 pieces per side, including two special tokens. Check `pieces` and
`unknown_piece_rate` in `plan.json` for the actual vocabulary and coverage.

Tiny and Small stop after five validation checks without improvement in
perplexity and export the best validated checkpoint. Set `early_stopping` to
change this patience or to `0` to disable it. Without early stopping or
validation data, Pairtrain exports the final checkpoint.

With validation data and automatic precision, Pairtrain scores FP32 and
INT8 on up to 5,000 validation pairs. It selects INT8 if the model is smaller
and loses at most 0.5 BLEU points. Without validation data, automatic
precision selects FP32. `result.json` records the selected step, precision,
archive path and, when available, test BLEU and chrF scores.

The archive contains the tokenizer, CTranslate2 model, metadata and a short
README. Applications translating paragraphs may also need their own
[sentence splitter](https://argos-translate.readthedocs.io/en/latest/source/troubleshooting.html#offline-translation).

## Memory and GPU selection

Run `pairtrain system` to inspect CPUs, RAM and GPUs. On systems without
`/proc/meminfo`, install `psutil` for RAM detection.

The [CPU installation](../README.md#try-it-on-cpu) uses CPU-only PyTorch.
The inventory can list GPUs that PyTorch cannot use. With a GPU-enabled
build of PyTorch, preview a run on the first visible GPU (index 0).

```sh
pairtrain train data/train.en data/train.de --clean --preset small --device cuda --plan-only
```

`--plan-only` uses the target vocabulary and 24 tokens per accepted pair.
It skips splitting, tokenization and the GPU trial. Training checks memory
before scanning and again with the fitted vocabulary. On GPU it also measures
two disposable updates on full-length synthetic batches.

These [estimates](../pairtrain/memory.py) assume four threads, full training
and validation buckets, the target vocabulary and a length limit of 256.

| Preset | CPU run RAM (GiB) | GPU run RAM (GiB) | GPU run VRAM (GiB) |
|---|---:|---:|---:|
| Tiny | 1.82 | 0.95 | 1.03 |
| Small | 4.16 | 1.55 | 3.15 |
| Normal | 7.27 | 2.66 | 5.98 |
| Large | 14.21 | 5.33 | 12.29 |

Pairtrain budgets 85% of usable RAM and 85% of free VRAM separately. If a
run exceeds either budget, it stops and prints the shortfall. Free memory,
choose a smaller preset or lower `batch_tokens` and increase `accumulation`
to keep the same effective batch size. Other processes can still consume
memory after these checks.
