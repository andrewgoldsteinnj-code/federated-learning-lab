# Federated learning lab: rules for Claude Code

Read DECISIONS.md before starting work. Log finished work in PROGRESS.md.

## Rules
- Build fresh. No code, data or client details from any company or college. All data is synthetic and labelled so.
- No secrets ever. Never commit keys, tokens or .env files.
- Pure Python, standard library only. No Flower, numpy or torch. Ask Andrew before adding a dependency or anything that costs money.
- No network and no real data. Everything runs in one process.
- Every number in the README comes from `results/results.json`. Rebuild with `python -m fl.run` then `python -m fl.readme`. A test checks the README block is current.
- Settings live in `fl/config.py` and are fixed before running. Do not tune them to improve a number. Report weak and negative results.
- Honest labels: the code is not Flower, DP is client-level, and the models are tiny.
- Plain writing: no em dashes, no filler. A test checks the em dash rule.
- The README says it was built with Claude Code and reviewed by Andrew Goldstein, and lists known limits.
- Andrew reviews and merges every change. Small and done beats big. New ideas go in NEXT.md.

## Workflow
- Work on a feature branch and open a draft PR. Never push to main.
- Tests must pass before finishing: `python -m pytest -q`.
- Before every push or PR, run `scripts/check.sh` and paste its summary block into the PR description. GitHub Actions may be unavailable, so don't rely on it.
- Dev tools: `pip install -r requirements-dev.txt`.
