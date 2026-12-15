"""Attacks on privacy: update inversion and membership inference."""
import random

from . import config
from .model import cosine, loss, norm, grad, predict_proba


def single_example_update(w, x, y, lr):
    """What a client holding one example sends after one local step."""
    g = grad(w, [x], [y])
    return [-lr * a for a in g]


def invert_update(update):
    """Recover the example's direction from a one-example update.

    update = -lr * (p - y) * [x, 1]. So update[:d] / update[-1] = x exactly. We keep only the
    sign of the last entry, which gives a positive multiple of x and is steadier under noise."""
    sign = 1.0 if update[-1] > 0 else -1.0
    return [a * sign for a in update[:-1]]


def local_dp(update, clip, z, rng):
    """Client-side defence: clip, then add Gaussian noise before sending."""
    n = norm(update)
    u = update if n <= clip or n == 0 else [a * (clip / n) for a in update]
    return [a + (rng.gauss(0, z * clip) if z > 0 else 0.0) for a in u]


def inversion_experiment(d, z, trials, seed):
    """Mean cosine between the recovered direction and the true example, over random trials."""
    rng = random.Random(f"inv-{seed}-{z}")
    cs = []
    for _ in range(trials):
        w = [rng.gauss(0, 0.3) for _ in range(d + 1)]
        x = [rng.gauss(0, 1) for _ in range(d)]
        y = rng.randint(0, 1)
        upd = single_example_update(w, x, y, lr=0.5)
        sent = local_dp(upd, config.CLIP_C, z, rng) if z > 0 else upd
        xhat = invert_update(sent)
        cs.append(cosine(xhat, x))
    return sum(cs) / len(cs)


def auc(pos, neg):
    """Probability a random positive scores higher than a random negative (ties count half)."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + 1 + j) / 2.0
        ranks_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (ranks_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def membership_auc(w, members, nonmembers):
    """Loss-threshold attack: lower loss means more likely a training example."""
    m = [-loss(w, x, y) for x, y in members]
    n = [-loss(w, x, y) for x, y in nonmembers]
    return auc(m, n)
