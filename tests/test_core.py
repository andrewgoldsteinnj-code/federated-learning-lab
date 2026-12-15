import math
import random

from fl import aggregate, config, privacy, privacy_attacks as pa, server
from fl.client import BackdoorClient, Client, SignFlipClient
from fl.data import make_world, with_trigger
from fl.model import accuracy, cosine, grad, loss, norm


def small_world(seed=0, d=8, n_clients=6, n_per=40):
    return make_world(seed, d, n_clients, n_per, 300)


LOCAL = dict(epochs=2, lr=0.5, batch=10)


# model
def test_gradient_matches_finite_differences():
    rng = random.Random(1)
    d = 5
    w = [rng.gauss(0, 1) for _ in range(d + 1)]
    xs = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(7)]
    ys = [rng.randint(0, 1) for _ in range(7)]
    g = grad(w, xs, ys)
    for j in range(d + 1):
        e = 1e-6
        a = list(w); a[j] += e
        b = list(w); b[j] -= e
        fa = sum(loss(a, x, y) for x, y in zip(xs, ys)) / 7
        fb = sum(loss(b, x, y) for x, y in zip(xs, ys)) / 7
        assert abs((fa - fb) / (2 * e) - g[j]) < 1e-5


def test_accuracy_counts_correctly():
    w = [1.0, 0.0]
    assert accuracy(w, [[1.0], [-1.0]], [1, 0]) == 1.0
    assert accuracy(w, [[1.0], [-1.0]], [0, 1]) == 0.0


# data
def test_world_is_deterministic_and_trigger_feature_is_ignored_by_labels():
    a, b = small_world(3), small_world(3)
    assert a["clients"][0][0][0] == b["clients"][0][0][0]
    assert a["w_true"][config.TRIGGER_FEATURE] == 0.0
    assert small_world(3)["clients"][0][0] != small_world(4)["clients"][0][0]


# aggregators
def test_fedavg_is_weighted_mean():
    assert aggregate.fedavg([[1.0], [3.0]], [1, 3]) == [2.5]


def test_median_ignores_one_outlier_but_mean_does_not():
    d = [[1.0], [1.1], [0.9], [1000.0]]
    assert abs(aggregate.median(d)[0] - 1.05) < 1e-9
    assert aggregate.fedavg(d, [1] * 4)[0] > 100


def test_trimmed_mean_drops_extremes():
    d = [[-100.0], [1.0], [2.0], [3.0], [100.0]]
    assert aggregate.trimmed_mean(d, None, None, beta=0.2) == [2.0]
    assert aggregate.trimmed_mean(d, None, None, beta=0.0)[0] == 1.2


def test_clip_to_median_norm_bounds_the_outlier():
    d = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [100.0, 0.0]]
    out = aggregate.clip_to_median_norm(d)
    assert norm(out) <= 1.0 + 1e-9


def test_dp_mean_clips_and_noise_scales_with_z():
    rng = random.Random(0)
    big = [[30.0, 40.0]] * 4
    assert abs(norm(aggregate.dp_mean(big, [1] * 4, rng, clip=1.0, z=0.0)) - 1.0) < 1e-9
    outs = [aggregate.dp_mean([[0.0]] * 4, [1] * 4, rng, clip=1.0, z=2.0)[0] for _ in range(4000)]
    sd = (sum(o * o for o in outs) / len(outs)) ** 0.5
    assert abs(sd - 2.0 / 4) < 0.05      # std of the sum is z*clip, divided by n


def test_unknown_aggregator_is_an_error():
    try:
        aggregate.make("nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# privacy accounting
def test_delta_at_zero_epsilon_matches_closed_form():
    for mu in (0.5, 1.0, 3.0):
        assert abs(privacy.delta_for(0.0, mu) - math.erf(mu / (2 * math.sqrt(2)))) < 1e-12


def test_epsilon_composition_identity_and_monotonic():
    assert abs(privacy.epsilon(2.0, 4, 1e-5) - privacy.epsilon(1.0, 1, 1e-5)) < 1e-9
    assert privacy.epsilon(1.0, 30, 1e-5) > privacy.epsilon(2.0, 30, 1e-5) > privacy.epsilon(4.0, 30, 1e-5)
    assert privacy.epsilon(1.0, 60, 1e-5) > privacy.epsilon(1.0, 30, 1e-5)
    assert privacy.epsilon(1.0, 30, 1e-3) < privacy.epsilon(1.0, 30, 1e-8)
    assert math.isinf(privacy.epsilon(0.0, 30, 1e-5))


def test_epsilon_satisfies_its_delta():
    z, t, delta = 3.0, 10, 1e-5
    e = privacy.epsilon(z, t, delta)
    mu = math.sqrt(t) / z
    assert privacy.delta_for(e, mu) <= delta * 1.0001
    assert privacy.delta_for(e * 0.98, mu) > delta


# clients and attacks
def test_signflip_client_negates_and_scales_the_honest_update():
    wd = small_world()
    w = [0.0] * (wd["d"] + 1)
    h, _ = Client(0, wd["clients"][0], LOCAL, 0).fit(w, 0)
    m, _ = SignFlipClient(0, wd["clients"][0], LOCAL, 0).fit(w, 0)
    assert all(abs(b + config.SIGNFLIP_SCALE * a) < 1e-9 for a, b in zip(h, m))


def test_backdoor_client_pushes_the_trigger_feature_weight_up():
    wd = small_world()
    w = [0.0] * (wd["d"] + 1)
    d, _ = BackdoorClient(0, wd["clients"][0], LOCAL, 0).fit(w, 0)
    assert d[config.TRIGGER_FEATURE] > 0
    h, _ = Client(0, wd["clients"][0], LOCAL, 0).fit(w, 0)
    assert d[config.TRIGGER_FEATURE] > abs(h[config.TRIGGER_FEATURE])


def test_with_trigger_does_not_change_the_input():
    x = [0.0, 1.0]
    assert with_trigger(x)[config.TRIGGER_FEATURE] == config.TRIGGER_VALUE
    assert x[0] == 0.0


def test_clean_run_learns_and_is_repeatable():
    wd = small_world()
    w1, h1 = server.run(wd, 10, LOCAL, server.make_agg("fedavg"), seed=0)
    w2, h2 = server.run(wd, 10, LOCAL, server.make_agg("fedavg"), seed=0)
    assert w1 == w2
    assert h1[-1] > 0.65


def test_poisoning_hurts_fedavg_and_median_resists():
    wd = small_world(n_clients=10)
    kw = dict(attack="signflip", n_malicious=2, seed=0)
    _, clean = server.run(wd, 10, LOCAL, server.make_agg("fedavg"), seed=0)
    _, bad = server.run(wd, 10, LOCAL, server.make_agg("fedavg"), **kw)
    _, med = server.run(wd, 10, LOCAL, server.make_agg("median"), **kw)
    assert bad[-1] < clean[-1] - 0.1
    assert med[-1] > bad[-1] + 0.1


def test_backdoor_works_on_fedavg():
    wd = small_world(n_clients=10)
    w, _ = server.run(wd, 10, LOCAL, server.make_agg("fedavg"), attack="backdoor", n_malicious=2, seed=0)
    w0, _ = server.run(wd, 10, LOCAL, server.make_agg("fedavg"), seed=0)
    assert server.backdoor_rate(w, wd) > server.backdoor_rate(w0, wd) + 0.2


# privacy attacks
def test_inversion_is_exact_without_noise():
    rng = random.Random(5)
    for _ in range(50):
        d = 10
        w = [rng.gauss(0, 0.5) for _ in range(d + 1)]
        x = [rng.gauss(0, 1) for _ in range(d)]
        upd = pa.single_example_update(w, x, rng.randint(0, 1), 0.5)
        assert abs(cosine(pa.invert_update(upd), x) - 1.0) < 1e-9


def test_inversion_fails_under_strong_local_noise():
    assert pa.inversion_experiment(10, 0.0, 100, 0) > 0.999
    assert abs(pa.inversion_experiment(10, 4.0, 300, 0)) < 0.1


def test_local_dp_clips():
    rng = random.Random(0)
    out = pa.local_dp([30.0, 40.0], 1.0, 0.0, rng)
    assert abs(norm(out) - 1.0) < 1e-9


def test_auc_known_values():
    assert pa.auc([3, 4], [1, 2]) == 1.0
    assert pa.auc([1, 2], [3, 4]) == 0.0
    assert pa.auc([1, 1], [1, 1]) == 0.5
    assert abs(pa.auc([1, 3], [2]) - 0.5) < 1e-12


def test_membership_auc_is_high_for_a_model_that_memorised():
    pos = [([1.0], 1), ([2.0], 1)]
    neg = [([1.0], 0), ([2.0], 0)]
    assert pa.membership_auc([5.0, 0.0], pos, neg) > 0.99
