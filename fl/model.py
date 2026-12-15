"""Logistic regression on lists of floats. The last weight is the bias."""
import math


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def score(w, x):
    return sum(wi * xi for wi, xi in zip(w, x)) + w[-1]


def predict_proba(w, x):
    return sigmoid(score(w, x))


def loss(w, x, y):
    p = min(max(predict_proba(w, x), 1e-12), 1 - 1e-12)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def grad(w, xs, ys):
    """Mean gradient of the log loss over a batch. Length len(w)."""
    d = len(w) - 1
    g = [0.0] * (d + 1)
    for x, y in zip(xs, ys):
        r = predict_proba(w, x) - y
        for j in range(d):
            g[j] += r * x[j]
        g[d] += r
    n = len(xs)
    return [v / n for v in g]


def accuracy(w, xs, ys):
    ok = sum(1 for x, y in zip(xs, ys) if (score(w, x) > 0) == (y == 1))
    return ok / len(xs)


def norm(v):
    return math.sqrt(sum(a * a for a in v))


def cosine(a, b):
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)
