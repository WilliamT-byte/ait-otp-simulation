# AIT-OTP-Simulator

A CSCE 477 project that compares defenses against artificially inflated
traffic (AIT) in SMS one-time password (OTP) systems. It generates synthetic
requests offline and sends no SMS messages.

## Research question

How do rate limits and a Random Forest perform as synthetic attack traffic
becomes more distributed? We compare them with a no-defense control using
attack recall, legitimate block rate, time to first attack block, and
simulated SMS charges. A separate benchmark measures how results change
with a realistic legitimate-traffic profile.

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

Run from the repository root. This command trains a separate forest on an
independent simulation (seed + 1000) of each workload. It uses the YAML
thresholds, which default to 0.5 for the forest and 2 for the device count.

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
legitimate requests blocked. A rate is `N/A` when that class is absent.
First detection is the simulated time from the first attack request to the
first blocked attack request, or `N/A` when no attack is blocked. SMS cost
covers allowed requests. Cost prevented covers all blocked requests, including
legitimate ones. The summary sums prices as decimals and rounds the totals
to cents.

Excerpt from the default run with scenario-matched training:

```
scenario             defense       attacks blocked  legit blocked first detection (s)   SMS cost  cost prevented
spread_out           none                    0.00%          0.00%                 N/A    $224.02           $0.00
spread_out           ml                     28.99%          5.48%              623.71    $194.12          $29.90
spread_out           device_count            5.07%          0.33%             1725.79    $219.73           $4.29
```

### Configuration

All experiment settings live in the YAML file
(see [`config/simulation_config.yaml`](config/simulation_config.yaml)):

| Key | Meaning |
| --- | --- |
| `simulation.duration_hours` | Length of the simulated period |
| `simulation.random_seed` | Master seed; same seed gives identical results |
| `users.number` | Size of the simulated user population |
| `legitimate_traffic.average_requests_per_user_per_day` | Mean initial OTP requests per legitimate user per day |
| `legitimate_traffic.profile` | `legacy` by default. Set to `realistic` for busy hours, verification retries, and second devices. |
| `attacks` | List of scenarios. `type` selects `high_volume`, `distributed`, or `low_and_slow`. `name` labels it in the results and defaults to `type`. The remaining keys configure the selected generator. |
| `defenses` | Configurations to compare: `none`, `ml`, `device_count`, `rate_limit`, `risk_rules` |
| `rate_limit.limits` | Configurable thresholds and windows by IP, account, device, and destination |
| `device_count.threshold` | Block when the device has at least this many prior attempts in the last hour. Defaults to 2. Blocked attempts count toward future decisions. |
| `ml.threshold` | Block when the Random Forest attack score is at or above this |
| `risk_rules.cutoff` | Block when the risk score is at or above this. Defaults to 1.0 |
| `risk_rules.rules.<signal>` | `threshold`, `window_seconds`, and `weight` for each enabled signal; see [Risk rules defense](#risk-rules-defense) |
| `cost.default_sms_cost` | USD per SMS for destinations not listed below |
| `cost.sms_cost_per_country` | Per-destination-country SMS price, e.g. `{LV: 0.25}` |

The default scenarios replay the same 19,869 legitimate requests over 24
hours with seed 42.

| Scenario | Synthetic sources | Attack requests | Timing |
| --- | ---: | ---: | --- |
| `concentrated` | 10 | 10,000 | A burst window per source |
| `spread_out` | 1,000 | 10,000 | Uniform across the day |
| `low_and_slow` | 100 | 2,400 | Roughly hourly per source |

## Reproduce the frozen-model comparison

The report's frozen-model comparison uses a single forest and both cutoffs
saved from separate concentrated training and validation runs. Calibration
used commit `53b0479` and a 1% validation false-positive budget. Evaluation used
`e4f417d` and its default YAML configuration (seed 42). Run from the
repository root with the environment from Setup active.

```bash
repo_dir=$(pwd)
replay_dir=$(mktemp -d)
git worktree add --detach "$replay_dir/calibration" 53b0479
git worktree add --detach "$replay_dir/evaluation" e4f417d

(cd "$replay_dir/calibration" && python -B -m experiments.train_ml \
    --save-calibration "$repo_dir/results/report-calibration.joblib")
(cd "$replay_dir/evaluation" && python -B -m experiments.evaluate_holdout \
    --calibration "$repo_dir/results/report-calibration.joblib" \
    --out "$repo_dir/results/report-replay")

git worktree remove "$replay_dir/calibration"
git worktree remove "$replay_dir/evaluation"
rmdir "$replay_dir"
```

The evaluation loads the forest cutoff of `0.05461891964731361` and device
cutoff of `2` from the saved file. Each workload starts with fresh detector
state. The forest and device rule both blocked 99.80% of concentrated attack
requests. On spread-out traffic they blocked 1.23% and 5.07%, respectively.
Both blocked zero low-and-slow attack requests. Their legitimate block
rates were 0.10% and 0.33% in every workload.

For the report's SMS cost, sum `sms_cost` for allowed rows using decimal
arithmetic. For attack cost avoided, sum it for rows where `allowed=False`
and `is_attack=True`. Group each sum by scenario and defense and round
only the totals to cents.

## Reproduce the five-seed comparisons

The legacy profile run used commit `5cea549` and
[`config/baseline_comparison.yaml`](config/baseline_comparison.yaml).
The realistic profile run used commit `ce5c84e` and the same YAML with
`profile: realistic` added under `legitimate_traffic`. To rerun the
realistic profile, make that edit to a copy of the YAML and run:

```bash
python -m experiments.compare_defenses \
  --config path/to/realistic-config.yaml --out results/realistic-comparison
```

Each profile fits the two-feature forest on base seed 100 and calibrates
all three active configurations on seed 200 at a shared 1% validation
false-positive budget. The calibrated settings stay fixed for evaluation
seeds 300, 400, 500, 600, and 700. All three workloads appear in every
split, and their attack requests are identical between profiles at each
seed. The output includes one request CSV per seed, `metrics.csv`, and
`run.json` with the full configuration, cutoffs, and source commit.
Use a fresh output directory to rerun an experiment.
See [profile settings and chart commands](experiments/README.md).

Mean results across the five realistic-profile evaluation seeds:

| Configuration | Concentrated recall | Spread-out recall | Low-and-slow recall | Legitimate block rate |
| --- | ---: | ---: | ---: | ---: |
| No defense | 0.00% | 0.000% | 0.00% | 0.000% |
| Device count | 99.70% | 0.484% | 0.00% | 0.184% |
| Configurable rate limits | 99.70% | 0.484% | 0.00% | 0.184% |
| Random Forest | 99.70% | 0.002% | 0.00% | 0.018% |

The two rate-limit configurations made identical decisions on these streams.
The forest blocked one of 50,000 spread-out attack requests. Under the
legacy profile, all three active configurations had the same decisions,
with mean spread-out recall of 4.92% and a legitimate block rate of 0.32%.
These comparisons include recalibration for each profile.

The [expanded benchmark](experiments/README.md#compare-risk-rules-and-both-forests)
compares six configurations on the same five held-out seeds. Adding account,
destination, and destination-country counts increased the forest's mean recall
from 0.002% to 16.022% on spread-out traffic and from 0% to 29.092% on
low-and-slow traffic. The expanded forest exceeded 1% false positives on
five of 15 held-out workload/seed pairs under a 1% pooled validation budget.
See the [seed metrics](experiments/results/expanded/metrics.csv),
[summary](experiments/results/expanded/summary.csv),
[chart](experiments/results/expanded/recall-and-false-positives.png), and
[run settings](experiments/results/expanded/run.json).

Published benchmark summaries and run settings are available for the
[legacy profile](experiments/results/legacy) and
[realistic profile](experiments/results/realistic). Each directory includes
per-seed metrics, the chart and its summary, and the exact configuration
and revision in `run.json`.

## Report

The [LaTeX report](report/draft_report.tex) documents both the frozen-model
experiment and the five-seed benchmark. Build it from `report/` with
`latexmk -pdf draft_report.tex` using a TeX installation with IEEEtran,
`cite`, and `hyperref`.

## Output columns (`results.csv`)

Request fields (`timestamp`, `user_id`, `device_id`, `ip_address`,
`ip_country`, `destination_id`, `destination_country`, `verified`,
`is_attack`, `request_id`) plus `scenario`, `defense`, `allowed`, `score`,
`reason`, and `sms_cost` (price of that SMS; incurred only when `allowed`).
For `device_count`, `score` is the number of prior attempts in the window.
For `risk_rules`, `score` is the risk score and `reason` names the signal that
contributed most to the block, e.g. `risk_rules:device`.

### Risk rules defense

`risk_rules` (`src/defenses/rules.py`, counts from `src/defenses/features.py`)
combines several rolling counts into one score. For each enabled signal it
counts prior attempts (allowed or blocked) that share the current request's
value within `window_seconds`. It uses only fields available before the SMS
is sent; labels and verification outcomes are never read. Each rule adds

    weight * min(prior_count / threshold, 1)

so it ramps up linearly and is capped at `weight`. The score is the sum, and
the request is blocked when `score >= cutoff`. A rule whose weight is below
the cutoff cannot block on its own. Ties for the top contributor go to the
earlier signal in the table below.

| Signal | Groups by | What it measures |
| --- | --- | --- |
| `ip` | `ip_address` | Bursts from one network source; many simulated legitimate users share an IP |
| `device` | `device_id` | Repeated requests from one device |
| `account` | `user_id` | Repeated requests for one account, whatever device or IP is used |
| `destination` | `destination_id` | Repeated SMS to one phone number; shared numbers are legitimately busy |
| `destination_country` | `destination_country` | Country-wide surges, e.g. pumping toward premium-rate ranges |
| `geo_mismatch` | `ip_address`, cross-border only | Prior requests from this IP whose `destination_country` differs from `ip_country`; zero when the current request stays within one country |

Omit a signal from `risk_rules.rules` to disable it. Every replay builds a new
detector, so no history carries over between scenarios.

For a standard replay with risk rules, copy the `risk_rules` section from
[`config/expanded_comparison.yaml`](config/expanded_comparison.yaml) into a
copy of `config/simulation_config.yaml` and add `risk_rules` to its
`defenses` list. The expanded benchmark keeps rule weights, windows, and
reference counts fixed and selects the blocking cutoff on a separate
validation seed. In the legacy profile each legitimate user has one device,
account, and destination, so those rules rise together and their partial
contributions can reach the cutoff (3 requests in an hour by one user scores
about 1.0). Without `simulation.shared_destinations_per_country`, attack
destinations are unique per request, so the `destination` rule only adds
score to legitimate users; calibrate it with pools enabled. Every simulated
request currently has `ip_country == destination_country`, so `geo_mismatch`
stays at zero until the traffic generators produce cross-border requests.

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
python -m src.simulator.legitimate   # demo: 24h of realistic legitimate traffic
python -m src.simulator.attacks      # demo: 10 attackers x 1000 requests
python -m src.simulator.users        # demo: print 10 realistic simulated users
python -m experiments.train_ml       # Random Forest vs device-count rule study
```

The demos take no arguments. See
[`experiments/README.md`](experiments/README.md) for the ML experiment.
