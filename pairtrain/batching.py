"""Restart Eole's single-worker, pre-tokenized training iterator within a bucket."""

from itertools import cycle, islice

from eole.inputters.dynamic_iterator import AdaptiveWeightedMixer
from eole.inputters.text_corpus import ParallelCorpus
from eole.utils.misc import RandomShuffler


class SeekableCorpus(ParallelCorpus):
    """Report the next aligned byte offsets even when the source wraps independently."""

    def __init__(self, corpus, start):
        super().__init__(corpus.id, corpus.src, corpus.tgt)
        self.start = start
        self.streams = None

    def position(self):
        return (
            self.start
            if self.streams is None
            else tuple(f.tell() for f in self.streams)
        )

    def load(self, offset=0, stride=1):
        if offset or stride != 1:
            raise ValueError("Recovery requires a single data worker.")
        with open(self.src, "rb") as src, open(self.tgt, "rb") as tgt:
            self.streams = src, tgt
            for stream, position in zip(self.streams, self.start):
                stream.seek(position)
            self.start = (0, 0)
            for a, b in zip(src, tgt, strict=True):
                yield {
                    "src": a.strip().decode("utf-8"),
                    "tgt": b.strip().decode("utf-8"),
                    "sco": 1.0,
                }


class TrainingMixer(AdaptiveWeightedMixer):
    """Expose the per-source credits that Eole normally keeps inside a generator."""

    def __init__(self, dataset, state):
        original = dataset.mixer
        for name, iterable in original.iterables.items():
            position = state["offsets"][name] if state else (0, 0)
            iterable.corpus = SeekableCorpus(iterable.corpus, position)
        super().__init__(original.iterables, original.weights)
        self.credit = state["credit"] if state else dict.fromkeys(self.weights, 0.0)
        self.cyclic = not dataset.adjust_corpus_weights
        self.next_source = state["next_source"] if state else 0
        self.bucket_size = dataset.bucket_size
        self.shuffler = dataset.random_shuffler = RandomShuffler(
            state["shuffle"] if state else None
        )
        self.cursor = None

    def _sampling_order(self):
        order = cycle(self.weights)
        for _ in range(self.next_source):
            next(order)
        while True:
            self.cursor = {
                "offsets": {
                    name: it.corpus.position() for name, it in self.iterables.items()
                },
                "next_source": self.next_source,
                "credit": self.credit.copy(),
                "shuffle": self.shuffler.random_state,
                "batches": 0,
            }
            if self.cyclic:
                # The basic unweighted mixer visits each source once per cycle.
                self.next_source = (self.next_source + self.bucket_size) % len(
                    self.weights
                )
                yield from islice(order, self.bucket_size)
                continue
            # Match Eole's smooth weighted round robin, carrying fractional
            # credits across both bucket and checkpoint boundaries.
            for _ in range(self.bucket_size):
                total = sum(self.adjusted.values())
                for name, weight in self.adjusted.items():
                    self.credit[name] += weight / total
                name = max(self.credit, key=self.credit.get)
                self.credit[name] -= 1
                yield name


def training_batches(dataset, state=None):
    """Recreate at most one bucket, including its original batch permutation."""
    mixer = dataset.mixer = TrainingMixer(dataset, state)
    batches = iter(dataset)
    if state:
        # Reconstruct the consumed prefix on CPU. The model never sees it again.
        device = dataset.device
        dataset.device = "cpu"
        count = state["batches"]
        next(islice(batches, count - 1, count))
        dataset.device = device
        mixer.cursor["batches"] = count
    for batch in batches:
        mixer.cursor["batches"] += 1
        yield batch
