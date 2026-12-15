"""Run every experiment and write results/results.json. Pure Python, no network.

    python -m fl.run            # full run, a few minutes
"""
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

from . import config, privacy, privacy_attacks, server
from .data import make_world
from .model import accuracy

OUT = Path(__file__).resolve().parent.parent / "results" / "results.json"


def config_hash():
    keys = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def ms(vals):
    return dict(mean=round(statistics.mean(vals), 4), sd=round(statistics.pstdev(vals), 4), n=len(vals))


def world(seed, cfg=None):
    c = cfg or config.MAIN
    return make_world(seed, c["d"], c["n_clients"], c["n_per"], c["n_test"])


def centralized(seed):
    """Reference: the same data pooled in one place, same number of steps."""
    from .model import grad
    wd = world(seed)
    xs = [x for c in wd["clients"] for x in c[0]]
    ys = [y for c in wd["clients"] for y in c[1]]
    w = [0.0] * (wd["d"] + 1)
    for _ in range(config.MAIN["rounds"] * config.LOCAL["epochs"] * 3):
        g = grad(w, xs, ys)
        w = [a - config.LOCAL["lr"] * b for a, b in zip(w, g)]
    return accuracy(w, *wd["test"])


def exp_baseline():
    fed, cen = [], []
    for s in config.SEEDS:
        wd = world(s)
        w, h = server.run(wd, config.MAIN["rounds"], config.LOCAL, server.make_agg("fedavg"), seed=s)
        fed.append(h[-1])
        cen.append(centralized(s))
    return dict(federated=ms(fed), centralized=ms(cen))


def exp_poisoning():
    aggs = ["fedavg", "median", "trimmed_mean", "clip_median_norm"]
    res = {}
    n = config.MAIN["n_clients"]
    for frac in config.POISON_FRACTIONS:
        k = round(frac * n)
        row = {}
        for a in aggs:
            accs = []
            for s in config.SEEDS:
                wd = world(s)
                w, h = server.run(wd, config.MAIN["rounds"], config.LOCAL, server.make_agg(a, beta=config.TRIM_BETA),
                                  attack="signflip" if k else None, n_malicious=k, seed=s)
                accs.append(h[-1])
            row[a] = ms(accs)
        res[f"{int(frac * 100)}%"] = dict(malicious=k, accuracy=row)
    return res


def exp_backdoor():
    n = config.MAIN["n_clients"]
    k = 2
    aggs = {
        "fedavg": ("fedavg", {}),
        "median": ("median", {}),
        "trimmed_mean": ("trimmed_mean", {"beta": config.TRIM_BETA}),
        "clip_median_norm": ("clip_median_norm", {}),
        "dp_z1": ("dp", {"clip": config.CLIP_C, "z": 1.0}),
    }
    res = {"malicious": k, "clients": n}
    for label, (name, kw) in aggs.items():
        acc, bd, clean_bd = [], [], []
        for s in config.SEEDS:
            wd = world(s)
            w, h = server.run(wd, config.MAIN["rounds"], config.LOCAL, server.make_agg(name, **kw),
                              attack="backdoor", n_malicious=k, seed=s)
            acc.append(h[-1])
            bd.append(server.backdoor_rate(w, wd))
            w0, _ = server.run(wd, config.MAIN["rounds"], config.LOCAL, server.make_agg(name, **kw), seed=s)
            clean_bd.append(server.backdoor_rate(w0, wd))
        res[label] = dict(accuracy=ms(acc), backdoor_rate=ms(bd), backdoor_rate_without_attack=ms(clean_bd))
    return res


def exp_dp_utility():
    res = {}
    for z in config.DP_NOISE:
        accs = []
        for s in config.SEEDS:
            wd = world(s)
            w, h = server.run(wd, config.MAIN["rounds"], config.LOCAL,
                              server.make_agg("dp", clip=config.CLIP_C, z=z), seed=s)
            accs.append(h[-1])
        eps = privacy.epsilon(z, config.MAIN["rounds"], config.DELTA)
        res[str(z)] = dict(accuracy=ms(accs), epsilon=None if math.isinf(eps) else round(eps, 2))
    return res


def exp_inversion():
    res = {}
    for z in config.INVERT_NOISE:
        cos = [privacy_attacks.inversion_experiment(config.MAIN["d"], z, config.INVERT_TRIALS, s) for s in config.SEEDS]
        eps = privacy.epsilon(z, 1, config.DELTA)
        res[str(z)] = dict(mean_cosine=ms(cos), epsilon_per_update=None if math.isinf(eps) else round(eps, 2))
    return res


def exp_membership():
    res = {}
    for z in [0.0, 1.0, 2.0, 4.0]:
        aucs, accs = [], []
        for s in config.SEEDS:
            wd = world(s, config.MI)
            agg = server.make_agg("dp", clip=config.CLIP_C, z=z) if z > 0 else server.make_agg("fedavg")
            w, h = server.run(wd, config.MI["rounds"], config.MI_LOCAL, agg, seed=s)
            members = [(x, y) for c in wd["clients"] for x, y in zip(*c)]
            nonmem = list(zip(*wd["holdout"]))
            aucs.append(privacy_attacks.membership_auc(w, members, nonmem))
            accs.append(h[-1])
        eps = privacy.epsilon(z, config.MI["rounds"], config.DELTA)
        res[str(z)] = dict(auc=ms(aucs), accuracy=ms(accs), epsilon=None if math.isinf(eps) else round(eps, 2))
    return res


def main():
    t = time.time()
    out = dict(config_hash=config_hash(), seeds=config.SEEDS, delta=config.DELTA,
               config={k: getattr(config, k) for k in dir(config) if k.isupper()})
    for name, fn in [("baseline", exp_baseline), ("poisoning", exp_poisoning), ("backdoor", exp_backdoor),
                     ("dp_utility", exp_dp_utility), ("inversion", exp_inversion), ("membership", exp_membership)]:
        out[name] = fn()
        print(f"{name} done ({time.time() - t:.0f}s)", file=sys.stderr)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
