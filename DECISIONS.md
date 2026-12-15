# Decisions

- D1. No Flower for now. The issue says "Flower plus differential privacy". A pip dry run of flwr 1.46.0 on 2026-12-15 listed about 60 packages (including grpcio, protobuf, numpy, cryptography, fastapi and sqlalchemy), and its simulation mode adds more. That is a dependency decision for Andrew. Meanwhile the attacks and defences are the interesting part and do not need it. Client and server code uses Flower's names so a port is mechanical. I made this call so the work could go ahead, and it is stated at the top of the README.
- D2. Logistic regression, not a neural network. Gradients are exact and short, the update-inversion attack has a closed form, and a run takes 0.3 seconds, so five seeds and many settings fit in about a minute.
- D3. Full participation, uniform weights in the DP aggregator. That makes the sensitivity of the sum equal to the clip norm, so the accounting is exact and simple. Weighting by example count would break it.
- D4. Epsilon by Gaussian differential privacy: T releases of a Gaussian mechanism with noise multiplier z compose to mu = sqrt(T)/z, and delta(eps) has a closed form. This is exact here and tighter than the usual moments accountant. A test checks the closed form at eps = 0 and the composition identity.
- D5. Central DP and the server as attacker are different threat models. The inversion experiment uses client-side noise for that reason, and the README says central DP does not stop a curious server.
- D6. Settings are fixed in `fl/config.py` and hashed into the results. The membership inference setup is smaller and overfit-prone on purpose, chosen before the run so the attack has something to see. Results are reported whatever they are.
- D7. The backdoor trigger is a feature the true labels ignore, so a clean model has no reason to react to it. The clean rate is still not zero because of ordinary errors, so every backdoor row shows a no-attack baseline beside it.
- D8. Attackers are non-adaptive. Making them adaptive is NEXT.md.
- D9. `requirements-lock.txt` lists only pytest and its tools. The deps scan covers those.
