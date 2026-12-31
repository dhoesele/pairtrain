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
training, SentencePiece or export overrides. The command-line overrides
`--max-steps` and `--mixed-precision` also select custom mode and take
precedence over the TOML file. You can specify `--mode custom` explicitly.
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
| `[training]` | `mixed_precision`, `schedule`, `warmup_steps`, `keep_checkpoints`, `checkpoint_selection`, `average_checkpoints` |
| `[sentencepiece]` | `sample_pairs`, `sample_bytes`, `split_digits`, `nbest_size`, `alpha` |
| `[export]` | `precision` (`"float32"` or `"int8"`) |

`hidden_size` must be even and divisible by `heads`. Set `max_length` between
3 and 5,000 and `batch_tokens` at least as high. Setting `max_steps` overrides
the calculated step budget.

## Benchmark settings

The [runnable example](../examples/benchmark.toml) uses a small model on CPU.
For a longer GPU run, these sections can go in the same TOML file as your
training data. The example uses a separate validation set.

```toml
[validation]
source = "dev.en"
target = "dev.de"

[training]
mixed_precision = "fp16"
schedule = "noam"
learning_rate = 1.0
warmup_steps = 4000
max_steps = 100000
validation_interval = 2000
keep_checkpoints = 10
checkpoint_selection = "best"
average_checkpoints = 4
seed = 17

[sentencepiece]
sample_pairs = 500000
sample_bytes = 268435456
split_digits = true
```

### Mixed precision and Noam

FP32 training is the default. With `--device cuda`, use
`mixed_precision = "fp16"` (or `true`) for FP16 autocasting with gradient
scaling, or `"bf16"` on GPUs with native BF16 support. The same setting
applies to the disposable GPU trial and training. The memory estimate
keeps room for FP32 weights, gradients and AdamW state plus cached
low-precision weights. Throughput depends on the GPU and batch size.
The exported package still uses the separate `[export]` precision setting.

On a CPU-only runtime you can explicitly select `--mixed-precision bf16`.
CPU BF16 can be slower on processors without native support. Eole selects
the autocast device based on visible accelerators, so CPU BF16 requires a
runtime with no CUDA or MPS device visible.

The default `schedule = "none"` preserves the usual Eole learning-rate
settings. For `schedule = "noam"`, `learning_rate` is a multiplier
(default 1.0). At optimizer update `s`, Eole multiplies it by
`min(s / warmup_steps^1.5, 1 / sqrt(s)) / sqrt(hidden_size)`.
The rate increases linearly to the end of warmup and then falls with
the inverse square root of the step. `warmup_steps` requires Noam and
defaults to 4,000. Use a positive number of optimizer updates. Gradient
accumulation counts as one update.

### SentencePiece

The shared unigram tokenizer uses a seeded, unweighted reservoir from
the training split. Set positive `sample_pairs` and `sample_bytes` to
control its size (defaults 100,000 pairs and 32 MiB of in-memory strings).
When the byte limit is reached, Pairtrain shrinks the reservoir, keeps at
least one pair and continues sampling through the end. `plan.json` records
`sentencepiece.sampled_pairs`, the fitted vocabulary size in `pieces` and
`unknown_piece_rate`. Set `split_digits = true` to train SentencePiece with
individual digits. It defaults to false.

For subword regularization, add `nbest_size = -1` and `alpha = 0.1` under
`[sentencepiece]`. This draws one segmentation per side from the full
unigram lattice. A value from 2 to 512 limits the draw to the top N
segmentations. Higher positive `alpha` favors more likely segmentations.
Specifying only `alpha` enables full-lattice sampling. With sampling
enabled, `alpha` defaults to 0.1. The default `nbest_size = 0` keeps
deterministic best-path encoding.

Pairtrain uses `training.seed` for sampling and writes the training pieces
once before the first update. Each pass and resumed run reads the same
pieces. Validation, test and package translation always use best-path
encoding. The length check applies to the actual pieces used, including
two special tokens per side.

## Validation and export

In auto and custom modes, Pairtrain sets aside validation and test data
when at least 500 pairs pass the text checks and no external validation
set is supplied. A hash of each pair keeps
duplicates in the same split. Each holdout targets roughly 1% of the pairs,
up to about 5,000. Smaller datasets and demo runs use all pairs for training.

### External validation

Use `--validation dev.en dev.de`, `--validation-pairs dev.tsv.gz`, or a
`[validation]` table with `source` and `target`, `pairs` or `zip`. Paths
in TOML are relative to that file. For multiple datasets, repeat
`[[validation]]` tables. They form one unweighted validation set in file
order. Use the same language direction as the training data.

```sh
pairtrain train data/train.en data/train.de --validation data/dev.en data/dev.de --plan-only
```

An external set replaces automatic holdouts. All usable training pairs
remain in training, with no automatic test split. Only training data
contributes to the tokenizer sample, preset, step budget and source weights.
Supply disjoint datasets. Filters and deduplication run separately on the
validation set. Training row limits and demo caps apply only to training.

`check`, `train --plan-only` and training include a separate
`report.validation` with its own filenames, counts and original row numbers.
`clean` writes only the training inputs. During training, invalid validation
pairs need `--clean`, just like training pairs. An empty validation set or
unequal line counts stop the run. The whole accepted external set is used
for perplexity and export scoring.

### Checkpoint selection and averaging

Pairtrain saves every `validation_interval` updates and at the final step.
By default the interval is at most 2,000 updates. With validation or
averaging enabled, Pairtrain also aims for at least ten saves over a run.
`keep_checkpoints` controls how many recent `checkpoints/step_N` directories
to retain (default 10). Each includes weights, AdamW state and a
`progress.json` with the step, learning rate and validation perplexity when
available. Allow disk space for the retained checkpoints and a new save.

With validation data, `checkpoint_selection = "best"` (the default) chooses
the lowest perplexity among retained checkpoints, even with early stopping
disabled. Ties favor the later step. Tiny and Small stop after five checks
without improvement by default. Change `early_stopping` to set the patience
or use 0 to disable stopping. With early stopping, the best weights are
also protected if their full checkpoint rotates out. Without validation,
or with `checkpoint_selection = "last"`, selection uses the newest steps.

Set `average_checkpoints` to a positive integer up to `keep_checkpoints`.
The default of 1 exports a single model. Larger values average that many
top-ranked checkpoints, using all available candidates if fewer were saved.
Pairtrain averages the weights in FP32 before conversion. The original
optimizer checkpoints stay intact. `result.json` lists the contributing
`selected_steps` in rank order. `selected_step` is the first of those steps.
The reported best perplexity belongs to that individual checkpoint.

With validation data and automatic export precision, Pairtrain scores FP32
and INT8 on the external set or up to 5,000 automatic validation pairs.
It selects INT8 if the model is smaller
and loses at most 0.5 BLEU points. Without validation data, automatic
precision selects FP32. `result.json` records the selected step, precision,
archive path and, when available, test BLEU and chrF scores.

The archive contains the tokenizer, CTranslate2 model, metadata and a short
README. Applications translating paragraphs may also need their own
[sentence splitter](https://argos-translate.readthedocs.io/en/latest/source/troubleshooting.html#offline-translation).

## Recover a run

Keep the complete run directory, including `plan.json`, `report.json`,
the prepared files and `checkpoints/`. Point `--resume` at a trusted run
to pick its newest complete checkpoint, or specify an earlier retained
step. Each continuation gets a new directory. For example, use one of
these commands.

```sh
pairtrain train --resume runs/en-de --plan-only
pairtrain train --resume runs/en-de --run runs/en-de-continued
pairtrain train --resume runs/en-de/checkpoints/step_20000 --max-steps 60000 --run runs/en-de-longer
```

The step limit is an **absolute total**. The last command continues at
20,001 and targets 60,000. Without an override, the original limit applies.
Resuming a finished or early-stopped run repeats export. This checks host
RAM and skips the GPU trial, so a CPU-only machine can package a completed
GPU run. To continue training, set a larger `--max-steps`. To export a particular retained
step, specify its directory and set the limit to that step, with
`checkpoint_selection = "last"` and `average_checkpoints = 1`.

Leave off the original input, filtering and model options. Pairtrain verifies
the saved data and tokenizer, then reuses them without rereading the raw
corpora. It hard-links immutable files when possible and copies them across
filesystems. Treat these files as read-only. Recovery restores optimizer and
schedule counters, the mixed-precision scaler, random states, early-stopping
patience and each source's position in the shuffled training data. It
reconstructs at most one bucket. The saved thread count and device are the
defaults. Different hardware or thread counts can change numeric results.

An optional recovery TOML file can override `max_steps`, `keep_checkpoints`,
`checkpoint_selection` and `average_checkpoints` under `[training]`, plus
`[export].precision`. Use a full `step_N` from a run with recovery metadata.
Inference-only weights, older runs without this metadata and exported
`.argosmodel` files lack the state required to resume.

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
