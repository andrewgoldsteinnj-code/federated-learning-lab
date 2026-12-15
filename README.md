# Federated learning lab

Attack a small federated learning setup, then defend it, and measure both. Federated learning trains one model across many clients without collecting their data, but the updates the clients send can still be poisoned, can leak the data, and can hide a backdoor. This repo shows each attack working and tests the defences against it, with every number reported, including the ones that look bad.

Built with Claude Code, reviewed by Andrew Goldstein.

**This is not Flower.** The issue behind this repo asked for Flower plus differential privacy. This version is pure Python (standard library only), and the client and server classes use Flower's names (`fit`, parameters as lists) so a port is mechanical. A pip dry run of Flower 1.46.0 showed about 60 packages (grpc, protobuf, numpy, cryptography and more), and under this repo's rules that needs Andrew's OK first. See DECISIONS D1 and NEXT.md.

The model is logistic regression on made-up data. Nothing here touches real data, a network, or a real framework.

## What it covers

| Attack | Where | Defences tried |
| --- | --- | --- |
| Model poisoning (sign flip, boosted) | `fl/client.py` | median, trimmed mean, clip to median norm |
| Backdoor with a trigger feature | `fl/client.py` | the same three, plus DP clipping and noise |
| Update inversion (server recovers a client's example) | `fl/privacy_attacks.py` | client-side clipping and noise |
| Membership inference (loss threshold) | `fl/privacy_attacks.py` | DP noise on the sum |

Differential privacy is client-level: it hides whether a whole client took part. The privacy numbers are exact for this setting and are computed in `fl/privacy.py` with Gaussian differential privacy (see the file header).

## Run it

```
pip install -r requirements-dev.txt     # only pytest
python -m pytest -q
python -m fl.run                         # about one minute, writes results/results.json
python -m fl.readme                      # rebuilds the results block below
```

## Results

<!-- results:start -->
All numbers are the mean over 5 seeds (with the standard deviation across seeds) from `results/results.json`. Setup: 20 clients with 60 examples each, 30 features, 30 rounds, every client in every round, test set of 1000 fresh examples. The data is synthetic and the labels are noisy, so the best any model can do is limited.

Clean federated averaging reaches 72.0% (sd 1.7). The same data pooled in one place, trained the same number of steps, reaches 71.8% (sd 1.9).

### 1. Model poisoning (sign flip, update times -5) against four aggregators

Test accuracy after training. Malicious clients are a share of the 20.

| Malicious | fedavg | median | trimmed mean (20%) | clip to median norm |
| --- | --- | --- | --- | --- |
| 0% (0 clients) | 72.0% (sd 1.7) | 71.8% (sd 1.8) | 72.2% (sd 1.7) | 72.0% (sd 1.7) |
| 10% (2 clients) | 54.5% (sd 1.8) | 70.9% (sd 2.7) | 71.0% (sd 2.8) | 71.1% (sd 2.6) |
| 20% (4 clients) | 43.8% (sd 0.9) | 70.2% (sd 2.2) | 70.3% (sd 2.2) | 71.4% (sd 2.5) |
| 30% (6 clients) | 38.6% (sd 2.3) | 67.9% (sd 2.4) | 54.0% (sd 5.5) | 68.6% (sd 2.0) |
| 40% (8 clients) | 34.7% (sd 2.1) | 61.3% (sd 3.0) | 37.7% (sd 2.6) | 62.3% (sd 1.6) |

Plain averaging collapses with a few attackers. Median and clipping hold up to about 20 to 30 percent and then lose accuracy. The trimmed mean drops 20 percent from each end, so it fails once attackers pass 20 percent, as it should.

### 2. Backdoor (2 of 20 clients, trigger on a feature the labels ignore)

Backdoor rate is the share of true-class-0 test rows that are classified 1 once the trigger is added. It is not zero without an attack, because ordinary errors also land there, so the third column is the baseline to compare with.

| Aggregator | Test accuracy | Backdoor rate under attack | Backdoor rate with no attack |
| --- | --- | --- | --- |
| clip_median_norm | 71.7% (sd 2.1) | 57.3% (sd 15.6) | 32.9% (sd 16.4) |
| dp_z1 | 70.9% (sd 2.1) | 69.2% (sd 15.2) | 39.2% (sd 19.2) |
| fedavg | 70.7% (sd 1.5) | 94.1% (sd 2.9) | 32.6% (sd 16.4) |
| median | 72.1% (sd 2.0) | 42.6% (sd 19.4) | 35.3% (sd 18.5) |
| trimmed_mean | 72.0% (sd 2.0) | 44.4% (sd 20.1) | 34.7% (sd 18.1) |

Averaging is backdoored. Median and trimmed mean mostly stop it. Clipping to the median norm helps less. Differential privacy with a fixed clip of 1.0 and noise 1.0 does not stop it here: the rate is well above its own no-attack baseline.

### 3. Differential privacy: what it costs (clip 1.0, delta 1e-05)

Client-level DP on the sum of updates, noise multiplier z. Epsilon is exact for this setting (Gaussian differential privacy, all clients every round, no sampling), counted over all rounds.

| Noise z | Epsilon | Test accuracy |
| --- | --- | --- |
| 0.0 | none (clip only) | 72.0% (sd 1.7) |
| 0.5 | 106.72 | 71.8% (sd 1.9) |
| 1.0 | 38.36 | 71.8% (sd 2.1) |
| 2.0 | 14.83 | 70.2% (sd 2.0) |
| 4.0 | 6.33 | 67.9% (sd 1.9) |

With only 20 clients the noise is large compared to the signal. Epsilon stays above 6 even at z = 4, which is a weak guarantee, and it costs accuracy.

### 4. Update inversion by the server (one example per client)

The server reads one client's update and recovers the example. Score is the cosine between the recovered and the true example (1.0 is exact, 0 is nothing). Noise here is added by the client before it sends, because the server is the attacker.

| Noise z | Epsilon per update | Mean cosine |
| --- | --- | --- |
| 0.0 | none | 1.000 |
| 0.5 | 10.0 | 0.072 |
| 1.0 | 4.38 | 0.024 |
| 2.0 | 1.99 | -0.000 |
| 4.0 | 0.93 | -0.002 |
| 8.0 | 0.43 | 0.004 |

Without protection the recovery is exact. Central DP does not help here, since the server sees the raw update before it adds noise.

### 5. Membership inference on the trained model

A smaller, overfit-prone setup (10 clients, 20 examples each, 60 features, 40 rounds), chosen before running. The attacker scores each example by its loss on the final model and tries to tell training examples from fresh ones. AUC 0.5 means no better than guessing.

| Noise z | Epsilon | Attack AUC | Test accuracy |
| --- | --- | --- | --- |
| 0.0 | no DP | 0.604 (sd 0.019) | 66.9% (sd 1.7) |
| 1.0 | 46.97 | 0.594 (sd 0.018) | 64.1% (sd 3.4) |
| 2.0 | 17.86 | 0.573 (sd 0.020) | 60.2% (sd 3.3) |
| 4.0 | 7.51 | 0.542 (sd 0.019) | 55.5% (sd 2.5) |

The attack is weak even with no defence, and noise brings it toward 0.5, but the noise also lowers accuracy, so part of the drop is simply a worse model.
<!-- results:end -->

## Known limits

- Logistic regression on 30 synthetic features, 20 clients. Results on deep models, real data, or other splits can differ a lot.
- Not Flower, and no network. The clients run in one process.
- Differential privacy is client-level, with every client in every round and uniform weights, so no sampling amplification. It protects the final model and the sum of updates against an outsider or a curious reader of the final model. It does not protect an update from the server that receives it (see the inversion table). Per-example DP-SGD is not implemented.
- Epsilon values are large. With 20 clients, a useful accuracy needs noise that gives epsilon around 6 or more. Treat small z values (epsilon above 20) as no real guarantee.
- The inversion attack is the easiest case: one example per update, no secure aggregation. Batches of many examples are not inverted here.
- The backdoor and sign-flip attackers are simple and non-adaptive. They do not know the defence. A strong adaptive attacker would do better, so these defence numbers are upper bounds on how well the defences work.
- The attacker's share, the boost factors, the clip norm and the noise levels are fixed in `fl/config.py` before running. They were not tuned. A different clip norm would change the DP and backdoor rows.
- Membership inference uses the loss-threshold attack only, and the AUC differences between rows are small next to the spread across seeds in places. Read the sd.
- Five seeds. Small differences between rows are not significant.
