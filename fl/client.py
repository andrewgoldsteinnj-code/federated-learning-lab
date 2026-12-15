"""Clients. Names follow Flower's NumPyClient (get_parameters, fit) so a port is mechanical.
This is not Flower: there is no network, no gRPC, and no flwr import."""
import random

from . import config
from .data import with_trigger
from .model import grad


class Client:
    def __init__(self, cid, data, local, seed):
        self.cid, self.xs, self.ys, self.local, self.seed = cid, data[0], data[1], local, seed

    def _train(self, w, xs, ys, rnd):
        rng = random.Random(f"fit-{self.seed}-{self.cid}-{rnd}")
        w = list(w)
        idx = list(range(len(xs)))
        for _ in range(self.local["epochs"]):
            rng.shuffle(idx)
            for s in range(0, len(idx), self.local["batch"]):
                b = idx[s:s + self.local["batch"]]
                g = grad(w, [xs[i] for i in b], [ys[i] for i in b])
                w = [wi - self.local["lr"] * gi for wi, gi in zip(w, g)]
        return w

    def fit(self, global_w, rnd):
        """Returns (update, number of examples). The update is local weights minus global."""
        w = self._train(global_w, self.xs, self.ys, rnd)
        return [a - b for a, b in zip(w, global_w)], len(self.xs)


class SignFlipClient(Client):
    """Model poisoning: sends the honest update times -scale."""

    def fit(self, global_w, rnd):
        d, n = super().fit(global_w, rnd)
        return [-config.SIGNFLIP_SCALE * a for a in d], n


class BackdoorClient(Client):
    """Trains on data where some rows carry the trigger and label 1, then boosts the update."""

    def fit(self, global_w, rnd):
        rng = random.Random(f"bd-{self.seed}-{self.cid}-{rnd}")
        xs, ys = [], []
        for x, y in zip(self.xs, self.ys):
            if rng.random() < config.BACKDOOR_POISON_FRAC:
                xs.append(with_trigger(x))
                ys.append(1)
            else:
                xs.append(x)
                ys.append(y)
        w = self._train(global_w, xs, ys, rnd)
        return [config.BACKDOOR_BOOST * (a - b) for a, b in zip(w, global_w)], len(xs)


ATTACKS = {"signflip": SignFlipClient, "backdoor": BackdoorClient}
