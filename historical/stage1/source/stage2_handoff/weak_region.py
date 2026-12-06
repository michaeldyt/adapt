"""Portable weak-region sampler. Share one instance across all training walkers."""

import random
from collections import deque


class WeakRegion:
    def __init__(self, levels, seed, slope_mid=6.0, friction_mid=0.30):
        self.groups = [[] for _ in range(4)]
        self.region = []
        for level, (slope, friction) in enumerate(levels):
            region = 2 * int(slope >= slope_mid) + int(friction >= friction_mid)
            self.groups[region].append(level)
            self.region.append(region)
        if not all(self.groups):
            raise ValueError("Specify a training pool with four populated regions")
        self.history = [deque(maxlen=32) for _ in self.groups]
        self.rng = random.Random(seed)
        self.covered = 0

    def draw(self):
        if self.covered < len(self.region):
            self.covered += 1
            return self.covered - 1
        if self.rng.random() < 0.5:
            return self.rng.randrange(len(self.region))
        rates = [(1 + sum(window)) / (2 + len(window)) for window in self.history]
        lowest = min(rates)
        region = self.rng.choice([idx for idx, rate in enumerate(rates) if rate == lowest])
        return self.rng.choice(self.groups[region])

    def finish(self, level, outcome):
        if not 0 <= level < len(self.region):
            raise ValueError("Unknown level")
        if outcome == "interrupted":
            return
        if outcome not in ("success", "timeout", "fall"):
            raise ValueError("Unknown outcome")
        self.history[self.region[level]].append(outcome == "success")
