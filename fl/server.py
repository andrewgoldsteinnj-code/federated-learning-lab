"""The training loop: every client takes part in every round."""
import random

from . import aggregate, config
from .client import ATTACKS, Client
from .data import with_trigger
from .model import accuracy, predict_proba, score


def run(world, rounds, local, agg, attack=None, n_malicious=0, seed=0):
    """Returns (final weights, history of test accuracy per round)."""
    d = world["d"]
    clients = []
    for cid, data in enumerate(world["clients"]):
        cls = ATTACKS[attack] if attack and cid < n_malicious else Client
        clients.append(cls(cid, data, local, seed))
    rng = random.Random(f"server-{seed}")
    w = [0.0] * (d + 1)
    xs, ys = world["test"]
    hist = []
    for rnd in range(rounds):
        outs = [c.fit(w, rnd) for c in clients]
        step = agg([o[0] for o in outs], [o[1] for o in outs], rng)
        w = [a + b for a, b in zip(w, step)]
        hist.append(accuracy(w, xs, ys))
    return w, hist


def backdoor_rate(w, world):
    """Share of true-label-0 test rows that are classified 1 once the trigger is added."""
    xs, ys = world["test"]
    rows = [with_trigger(x) for x, y in zip(xs, ys) if y == 0]
    return sum(1 for x in rows if score(w, x) > 0) / len(rows)


def make_agg(name, **kw):
    return aggregate.make(name, **kw)
