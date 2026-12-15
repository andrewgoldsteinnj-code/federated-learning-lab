"""Build the results block of README.md from results/results.json.

    python -m fl.readme
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- results:start -->", "<!-- results:end -->"


def pct(m):
    return f"{m['mean'] * 100:.1f}% (sd {m['sd'] * 100:.1f})"


def block(r):
    L = []
    n = len(r["seeds"])
    c = r["config"]
    m = c["MAIN"]
    L.append(f"All numbers are the mean over {n} seeds (with the standard deviation across seeds) from `results/results.json`. "
             f"Setup: {m['n_clients']} clients with {m['n_per']} examples each, {m['d']} features, "
             f"{m['rounds']} rounds, every client in every round, test set of {m['n_test']} fresh examples. "
             "The data is synthetic and the labels are noisy, so the best any model can do is limited.")
    L.append("")
    b = r["baseline"]
    L.append(f"Clean federated averaging reaches {pct(b['federated'])}. The same data pooled in one place, "
             f"trained the same number of steps, reaches {pct(b['centralized'])}.")
    L.append("")
    L.append("### 1. Model poisoning (sign flip, update times -5) against four aggregators")
    L.append("")
    L.append("Test accuracy after training. Malicious clients are a share of the 20.")
    L.append("")
    L.append("| Malicious | fedavg | median | trimmed mean (20%) | clip to median norm |")
    L.append("| --- | --- | --- | --- | --- |")
    for k, v in r["poisoning"].items():
        a = v["accuracy"]
        L.append(f"| {k} ({v['malicious']} clients) | {pct(a['fedavg'])} | {pct(a['median'])} | {pct(a['trimmed_mean'])} | {pct(a['clip_median_norm'])} |")
    L.append("")
    L.append("Plain averaging collapses with a few attackers. Median and clipping hold up to about 20 to 30 percent and then lose accuracy. "
             "The trimmed mean drops 20 percent from each end, so it fails once attackers pass 20 percent, as it should.")
    L.append("")
    bd = r["backdoor"]
    L.append(f"### 2. Backdoor ({bd['malicious']} of {bd['clients']} clients, trigger on a feature the labels ignore)")
    L.append("")
    L.append("Backdoor rate is the share of true-class-0 test rows that are classified 1 once the trigger is added. "
             "It is not zero without an attack, because ordinary errors also land there, so the third column is the baseline to compare with.")
    L.append("")
    L.append("| Aggregator | Test accuracy | Backdoor rate under attack | Backdoor rate with no attack |")
    L.append("| --- | --- | --- | --- |")
    for k, v in bd.items():
        if isinstance(v, dict):
            L.append(f"| {k} | {pct(v['accuracy'])} | {pct(v['backdoor_rate'])} | {pct(v['backdoor_rate_without_attack'])} |")
    L.append("")
    L.append("Averaging is backdoored. Median and trimmed mean mostly stop it. Clipping to the median norm helps less. "
             "Differential privacy with a fixed clip of 1.0 and noise 1.0 does not stop it here: the rate is well above its own no-attack baseline.")
    L.append("")
    L.append(f"### 3. Differential privacy: what it costs (clip {c['CLIP_C']}, delta {r['delta']})")
    L.append("")
    L.append("Client-level DP on the sum of updates, noise multiplier z. Epsilon is exact for this setting "
             "(Gaussian differential privacy, all clients every round, no sampling), counted over all rounds.")
    L.append("")
    L.append("| Noise z | Epsilon | Test accuracy |")
    L.append("| --- | --- | --- |")
    for k, v in r["dp_utility"].items():
        eps = "none (clip only)" if v["epsilon"] is None else str(v["epsilon"])
        L.append(f"| {k} | {eps} | {pct(v['accuracy'])} |")
    L.append("")
    L.append("With only 20 clients the noise is large compared to the signal. Epsilon stays above 6 even at z = 4, which is a weak guarantee, and it costs accuracy.")
    L.append("")
    L.append("### 4. Update inversion by the server (one example per client)")
    L.append("")
    L.append("The server reads one client's update and recovers the example. Score is the cosine between the recovered and the true example "
             "(1.0 is exact, 0 is nothing). Noise here is added by the client before it sends, because the server is the attacker.")
    L.append("")
    L.append("| Noise z | Epsilon per update | Mean cosine |")
    L.append("| --- | --- | --- |")
    for k, v in r["inversion"].items():
        eps = "none" if v["epsilon_per_update"] is None else str(v["epsilon_per_update"])
        L.append(f"| {k} | {eps} | {v['mean_cosine']['mean']:.3f} |")
    L.append("")
    L.append("Without protection the recovery is exact. Central DP does not help here, since the server sees the raw update before it adds noise.")
    L.append("")
    mi = r["membership"]
    M = c["MI"]
    L.append("### 5. Membership inference on the trained model")
    L.append("")
    L.append(f"A smaller, overfit-prone setup ({M['n_clients']} clients, {M['n_per']} examples each, {M['d']} features, {M['rounds']} rounds), chosen before running. "
             "The attacker scores each example by its loss on the final model and tries to tell training examples from fresh ones. "
             "AUC 0.5 means no better than guessing.")
    L.append("")
    L.append("| Noise z | Epsilon | Attack AUC | Test accuracy |")
    L.append("| --- | --- | --- | --- |")
    for k, v in mi.items():
        eps = "no DP" if v["epsilon"] is None else str(v["epsilon"])
        L.append(f"| {k} | {eps} | {v['auc']['mean']:.3f} (sd {v['auc']['sd']:.3f}) | {pct(v['accuracy'])} |")
    L.append("")
    L.append("The attack is weak even with no defence, and noise brings it toward 0.5, but the noise also lowers accuracy, so part of the drop is simply a worse model.")
    return "\n".join(L)


def build():
    r = json.loads((ROOT / "results" / "results.json").read_text())
    return f"{START}\n{block(r)}\n{END}"


def main():
    p = ROOT / "README.md"
    text = p.read_text()
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda m: build(), text, flags=re.S)
    p.write_text(new)


if __name__ == "__main__":
    main()
