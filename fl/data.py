"""Synthetic data. Every client, label and number here is made up."""
import random

from . import config
from .model import sigmoid


def make_world(seed, d, n_clients, n_per, n_test):
    rng = random.Random(f"world-{seed}")
    w = [rng.gauss(0, 1) for _ in range(d)]
    w[config.TRIGGER_FEATURE] = 0.0     # labels ignore the trigger feature
    scale = 1.5 / max(1e-9, sum(a * a for a in w) ** 0.5)
    w = [a * scale for a in w]
    clients = []
    for c in range(n_clients):
        shift = [rng.gauss(0, 0.4) for _ in range(d)]
        shift[config.TRIGGER_FEATURE] = 0.0
        xs, ys = [], []
        for _ in range(n_per):
            x = [rng.gauss(0, 1) + shift[j] for j in range(d)]
            xs.append(x)
            ys.append(1 if rng.random() < sigmoid(sum(a * b for a, b in zip(w, x))) else 0)
        clients.append((xs, ys))

    def draw(n):
        xs = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
        ys = [1 if rng.random() < sigmoid(sum(a * b for a, b in zip(w, x))) else 0 for x in xs]
        return xs, ys

    test = draw(n_test)
    return dict(w_true=w, clients=clients, test=test, d=d, holdout=draw(n_test))


def with_trigger(x):
    y = list(x)
    y[config.TRIGGER_FEATURE] = config.TRIGGER_VALUE
    return y
