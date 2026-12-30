# Pairtrain

Pairtrain is a Python CLI that trains a translation model in one direction
from local sentence pairs and exports an Argos Translate `.argosmodel`.

- Start in `pairtrain/cli.py`. Data validation lives in `data.py` and
  `cleaning.py`. Training runs through `prepare.py`, `training.py` and `export.py`.
- Keep `check` and `clean` usable with the Python 3.11+ standard library.
  Preserve input files, pair alignment and original row numbers.
- Run `python -m unittest discover -s tests -v` from the repository root.
  The `train` extra enables the CPU integration tests.
- Use the fixtures in `examples/` for tests. Keep local corpora, training
  runs and exported models out of Git.
