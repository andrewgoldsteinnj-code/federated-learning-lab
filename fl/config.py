"""Every setting for the experiments, fixed before any result was looked at."""

SEEDS = [0, 1, 2, 3, 4]
DELTA = 1e-5            # delta for every epsilon reported

MAIN = dict(d=30, n_clients=20, n_per=60, n_test=1000, rounds=30)
LOCAL = dict(epochs=2, lr=0.5, batch=20)

# Membership inference: small data and many features, so the model can overfit.
MI = dict(d=60, n_clients=10, n_per=20, n_test=600, rounds=40)
MI_LOCAL = dict(epochs=5, lr=0.5, batch=10)

TRIGGER_FEATURE = 0     # a feature the true labels ignore
TRIGGER_VALUE = 6.0
SIGNFLIP_SCALE = 5.0
BACKDOOR_BOOST = 5.0
BACKDOOR_POISON_FRAC = 0.5

TRIM_BETA = 0.2
CLIP_C = 1.0            # fixed clip norm for DP runs
POISON_FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4]
DP_NOISE = [0.0, 0.5, 1.0, 2.0, 4.0]   # noise multiplier z (0 means clip only)
INVERT_NOISE = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
INVERT_TRIALS = 300
