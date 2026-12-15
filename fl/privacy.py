"""Privacy accounting for the Gaussian mechanism, exact for full participation.

One release of a sum with L2 sensitivity C and noise std z*C is mu-Gaussian-DP with mu = 1/z.
T adaptive releases compose to mu = sqrt(T)/z. A mu-GDP mechanism is (eps, delta)-DP with
delta(eps) = Phi(-eps/mu + mu/2) - exp(eps) * Phi(-eps/mu - mu/2)   (Balle and Wang, 2018;
Dong, Roth and Su, 2019). We invert it by bisection.
"""
import math


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def delta_for(eps, mu):
    return _phi(-eps / mu + mu / 2.0) - math.exp(eps) * _phi(-eps / mu - mu / 2.0)


def epsilon(z, rounds, delta):
    """Smallest eps with delta(eps) <= delta. Returns inf when z is 0."""
    if z <= 0:
        return math.inf
    mu = math.sqrt(rounds) / z
    lo, hi = 0.0, 1.0
    while delta_for(hi, mu) > delta:
        hi *= 2
        if hi > 1e6:
            return math.inf
    for _ in range(200):
        mid = (lo + hi) / 2
        if delta_for(mid, mu) > delta:
            lo = mid
        else:
            hi = mid
    return hi
