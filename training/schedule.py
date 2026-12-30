"""Stage-specific training schedules, independent of test captures and quality scores."""

import random
from dataclasses import dataclass
from math import cos, pi


@dataclass(frozen=True)
class Recipe:
    epochs: int
    seed: int
    peak_lr: float
    warmup: int
    floor: float
    decay: float
    clip: float
    ema_rate: float
    penalty: float
    # smooth L1, MSE, structure, Charbonnier epsilon (matches the CUDA API).
    loss: tuple[float, float, float, float]

    def learning_rate(self, step, total_steps):
        warm = min(1.0, (step + 1) / self.warmup)
        cosine = (1.0 + cos(pi * step / total_steps)) / 2.0
        return self.peak_lr * warm * (self.floor + (1.0 - self.floor) * cosine)


RECIPES = {
    "G": Recipe(4, 1467, 0.00070, 50, 0.18, 0.006, 0.24, 0.065, 0.00035, (0.006, 1.0, 0.0054, 0.002)),
    "L": Recipe(1, 1467, 0.00048, 52, 0.16, 0.009, 0.12, 0.038, 0.00024, (0.006, 1.0, 0.0054, 0.002)),
    "H": Recipe(1, 3119, 0.00049, 35, 0.18, 0.007, 0.12, 0.032, 0.00020, (0.007, 1.0, 0.008, 0.002)),
}


def schedule(stage, count, epochs):
    """Yield scene index, query rotation index, and number of decision blocks."""
    recipe = RECIPES[stage]
    for epoch in range(epochs):
        generator = random.Random(recipe.seed + 6403 * epoch)
        order = list(range(count))
        generator.shuffle(order)
        budgets = [1] * count
        rotation = epoch
        if stage == "L":
            levels = (1, 1, 2, 3, 4, 5) if epoch == 0 else (1, 2, 3, 4, 6, 8)
            budgets = [levels[i % len(levels)] for i in range(count)]
            random.Random(recipe.seed + 271 + epoch).shuffle(budgets)
        if stage == "H":
            levels = (1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5)
            budgets = [levels[i % len(levels)] for i in range(count)]
            generator.shuffle(budgets)
            rotation += 2
        for i, blocks in zip(order, budgets, strict=True):
            yield i, rotation, blocks
