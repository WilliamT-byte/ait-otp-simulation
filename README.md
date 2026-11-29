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

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # numpy, scikit-learn, pyyaml
```

Run the tests:

```bash
python -m unittest discover -s tests
```

## Running the simulation

Run from the repository root (modules use package-relative imports, so
always use `-m`):

```bash
python -m src.run
python -m src.run --config config/my_experiment.yaml --out results/my_experiment
```

| Argument | Default | Description |
| --- | --- | --- |
| `--config` | `config/simulation_config.yaml` | YAML file describing the run |
| `--out` | `results` | Directory where `results.csv` is written |

For each scenario, the runner merges legitimate and attack traffic and
walks the combined stream once in timestamp order. Every configured defense
decides on each request before the runner moves on. Each defense has its own
state and simulated gateway. The runner prints a summary and writes one row
per request and defense to `<out>/results.csv`, grouped by request within
each scenario.

The summary reports the share of attack requests blocked and the share of
legitimate requests blocked. First detection is the simulated time from the
first attack request to the first blocked attack request. It is `N/A` when
no attack is blocked. SMS cost covers allowed requests. Cost prevented
covers blocked requests, including any legitimate requests blocked.

Example summary (default config):

```
scenario             defense       attacks blocked  legit blocked first detection (s)   SMS cost  cost prevented
concentrated         none                    0.00%          0.00%                 N/A    $224.02           $0.00
concentrated         ml                     99.77%          0.03%               55.00    $149.14          $74.87
concentrated         device_count           99.80%          0.33%               55.00    $148.68          $75.34
spread_out           none                    0.00%          0.00%                 N/A    $224.02           $0.00
spread_out           ml                     28.69%          5.46%              437.00    $194.37          $29.65
spread_out           device_count            5.05%          0.33%             1819.00    $219.74           $4.27
```

### Configuration

All experiment settings live in the YAML file
(see [`config/simulation_config.yaml`](config/simulation_config.yaml)):

| Key | Meaning |
| --- | --- |
| `simulation.duration_hours` | Length of the simulated period |
| `simulation.random_seed` | Master seed; same seed gives identical results |
| `users.number` | Size of the simulated user population |
| `legitimate_traffic.average_requests_per_user_per_day` | Mean OTP requests per legitimate user per day |
| `attacks` | List of attack scenarios. `type` selects the generator (`high_volume`), `name` labels it in results, every other key is passed to the generator (e.g. `number_of_attackers`, `requests_per_attacker`) |
| `defenses` | Defenses to compare: `none`, `ml`, `device_count` |
| `device_count.threshold` | Block when the device has at least this many prior attempts in the last hour. Defaults to 2. Blocked attempts count toward future decisions. |
| `ml.threshold` | Block when the Random Forest attack score is at or above this |
| `cost.default_sms_cost` | USD per SMS for destinations not listed below |
| `cost.sms_cost_per_country` | Per-destination-country SMS price, e.g. `{LV: 0.25}` |

The `ml` defense trains on a separate simulated run (seed + 1000) of the
same scenario, never on the traffic it is evaluated on. For a comparison
across unseen scenarios, see the
[frozen-model replay](experiments/README.md#replay-with-a-frozen-model).

### Output columns (`results.csv`)

Request fields (`timestamp`, `user_id`, `device_id`, `ip_address`,
`ip_country`, `destination_id`, `destination_country`, `verified`,
`is_attack`, `request_id`) plus `scenario`, `defense`, `allowed`, `score`,
`reason`, and `sms_cost` (price of that SMS; incurred only when `allowed`).
For `device_count`, `score` is the number of prior attempts in the window.

### Adding a component

- **Attack generator:** add it to `ATTACKS` in `src/run.py`.
- **Defense:** subclass `Defense` from `src/simulator/traffic.py` and add a
  branch in `build_defense` in `src/run.py`.
  `decide(request)` receives a `DecisionRequest` with fields available at
  arrival. For allowed requests, `observe(request, verified)` receives
  the simulated verification outcome. The attack label stays in the
  training and evaluation data.

## Other entry points

```bash
python -m src.simulator.legitimate   # demo: 10 users, 24h of legitimate traffic
python -m src.simulator.attacks      # demo: 10 attackers x 1000 requests
python -m src.simulator.users        # demo: print 10 simulated users
python -m experiments.train_ml       # Random Forest vs device-count rule study
```

The demos take no arguments. See
[`experiments/README.md`](experiments/README.md) for the ML experiment.
