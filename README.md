# AIT-OTP-Simulator

A safe, simulated environment for studying Artificially Inflated
Traffic (AIT) against SMS-based One-Time Password (OTP) systems.

## Research Question

How do different defensive techniques perform as artificially
inflated OTP traffic becomes increasingly distributed and
difficult to distinguish from legitimate user activity?

## Objectives

- Simulate legitimate OTP traffic
- Simulate multiple AIT attack patterns
- Evaluate rate limiting
- Evaluate rule/risk-based detection
- Evaluate machine-learning anomaly detection
- Measure detection and false-positive rates
- Measure detection latency
- Estimate SMS costs prevented
- Analyze defender costs
- Analyze attacker economics

## Safety

This project uses a simulated OTP/SMS environment and does not
send real SMS messages or interact with real telecommunications
services.

## Setup

Requires Python 3.12 (used by the ML experiments).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt   # numpy + scikit-learn
```

Run the tests:

```bash
python -m unittest discover -s tests
```

## Running

Run commands from the repository root. Modules must be run with `-m`
because they use package-relative imports.

The full simulation runner (`src/run.py`) is not built yet. Until it is,
each generator can be run on its own as a quick demo:

```bash
python3 -m src.simulator.legitimate   # 10 users, 24h of legitimate traffic
python3 -m src.simulator.attacks      # 10 attackers x 1000 requests (high-volume AIT)
python3 -m src.simulator.users        # print 10 simulated users
python -m experiments.train_ml        # train/compare Random Forest vs device-count rule
```

See [`experiments/README.md`](experiments/README.md) for the ML
experiment details and results.

These demos take no command-line arguments; their parameters are set in
each file's `if __name__ == "__main__":` block.
`config/simulation_config.yaml` is not read by anything yet.
