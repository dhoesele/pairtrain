"""Reproducible subword sampling for Pairtrain's shared unigram vocabulary."""

import math
import random


class UnigramSampler:
    """Draw segmentations using a local RNG, independent of native thread IDs."""

    def __init__(self, tokenizer, seed, nbest_size, alpha):
        self.tokenizer = tokenizer
        self.random = random.Random(seed)
        self.nbest_size = nbest_size
        self.unknown = tokenizer.unk_id()
        self.scores = [
            alpha * tokenizer.get_score(i) for i in range(tokenizer.get_piece_size())
        ]
        self.suffixes = {}
        if nbest_size == -1:
            # Traverse possible last pieces without scanning the entire vocabulary.
            for i in range(len(self.scores)):
                if not tokenizer.is_control(i) and i != self.unknown:
                    node = self.suffixes
                    for char in reversed(tokenizer.id_to_piece(i)):
                        node = node.setdefault(char, {})
                    node[None] = i

    def _draw(self, candidates, scores):
        if len(candidates) == 1:
            return candidates[0], scores[0]
        peak = max(scores)
        weights = [math.exp(score - peak) for score in scores]
        (item,) = self.random.choices(candidates, weights)
        return item, peak + math.log(sum(weights))

    def encode(self, text):
        if self.nbest_size != -1:
            paths = self.tokenizer.nbest_encode_as_ids(text, self.nbest_size)
            if not paths:
                return []
            scores = [sum(self.scores[i] for i in path) for path in paths]
            return self._draw(paths, scores)[0]

        # Sum the probability mass of every segmentation of each prefix in
        # log space. Sampling its last edge gives a backpointer for traceback.
        normalized = self.tokenizer.normalize(text)
        masses = [0.0]
        previous = [None]
        for end in range(1, len(normalized) + 1):
            node = self.suffixes
            edges, scores = [], []
            for start in range(end - 1, -1, -1):
                node = node.get(normalized[start])
                if node is None:
                    break
                if None in node:
                    token = node[None]
                    edges.append((start, token))
                    scores.append(masses[start] + self.scores[token])
            # With full character coverage, an unseen character cannot be
            # part of a longer piece. Its cost is shared by every path.
            if not edges:
                edge, mass = (end - 1, self.unknown), masses[-1]
            else:
                edge, mass = self._draw(edges, scores)
            previous.append(edge)
            masses.append(mass)
        result = []
        end = len(normalized)
        while end:
            end, token = previous[end]
            if token != self.unknown or not result or result[-1] != token:
                result.append(token)
        return result[::-1]
