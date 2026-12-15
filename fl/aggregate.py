"""Server aggregation rules. Each takes a list of client updates and returns one update."""
import math

from .model import norm


def _clip(v, c):
    n = norm(v)
    return v if n <= c or n == 0 else [a * (c / n) for a in v]


def fedavg(deltas, weights, rng=None):
    tot = float(sum(weights))
    return [sum(w * dl[j] for w, dl in zip(weights, deltas)) / tot for j in range(len(deltas[0]))]


def median(deltas, weights=None, rng=None):
    out = []
    for j in range(len(deltas[0])):
        col = sorted(dl[j] for dl in deltas)
        n = len(col)
        out.append(col[n // 2] if n % 2 else (col[n // 2 - 1] + col[n // 2]) / 2)
    return out


def trimmed_mean(deltas, weights=None, rng=None, beta=0.2):
    k = int(math.floor(beta * len(deltas)))
    out = []
    for j in range(len(deltas[0])):
        col = sorted(dl[j] for dl in deltas)
        kept = col[k:len(col) - k] if k else col
        out.append(sum(kept) / len(kept))
    return out


def clip_to_median_norm(deltas, weights=None, rng=None):
    """Clip every update to the median update norm, then average. No setting to tune."""
    norms = sorted(norm(d) for d in deltas)
    c = norms[len(norms) // 2]
    c = c if c > 0 else 1.0
    clipped = [_clip(d, c) for d in deltas]
    n = len(clipped)
    return [sum(d[j] for d in clipped) / n for j in range(len(clipped[0]))]


def dp_mean(deltas, weights, rng, clip=1.0, z=0.0):
    """Clip each update to `clip`, add Gaussian noise of std z*clip to the sum, divide by the
    number of clients. Uniform weights, so the sensitivity is only the clip norm."""
    n = len(deltas)
    clipped = [_clip(d, clip) for d in deltas]
    out = []
    for j in range(len(clipped[0])):
        s = sum(d[j] for d in clipped)
        if z > 0:
            s += rng.gauss(0, z * clip)
        out.append(s / n)
    return out


def make(name, **kw):
    if name == "fedavg":
        return fedavg
    if name == "median":
        return median
    if name == "trimmed_mean":
        return lambda d, w, r=None: trimmed_mean(d, w, r, beta=kw.get("beta", 0.2))
    if name == "clip_median_norm":
        return clip_to_median_norm
    if name == "dp":
        return lambda d, w, r: dp_mean(d, w, r, clip=kw["clip"], z=kw["z"])
    raise ValueError(f"unknown aggregator {name}")
