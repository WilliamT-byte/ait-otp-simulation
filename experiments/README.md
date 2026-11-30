# OTP detection experiments

From the repository root, use Python 3.12 to set up and run the baseline:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m experiments.train_ml
.venv/bin/python -m unittest discover -s tests
```

## Compare configurable rate limits

Copy `config/simulation_config.yaml` to a new file. Add `rate_limit` to its
`defenses` list and add the following section with the keys you want to
test. These thresholds are examples.

```yaml
rate_limit:
  limits:
    ip: {threshold: 20, window_seconds: 300}
    account: {threshold: 4, window_seconds: 3600}
    device: {threshold: 2, window_seconds: 3600}
    destination: {threshold: 4, window_seconds: 3600}
```

Run `python -m src.run --config path/to/your_config.yaml --out results/rate-limits`.
Each threshold is the number of prior attempts needed to block the next
request. It includes blocked attempts within the window. The CSV score is
the highest ratio of prior attempts to threshold across configured keys.
Blocked rows name the key with the highest ratio in `reason` (e.g.
`rate_limit:device`). The report's original `device_count` baseline
remains available as a separate defense.

## Compare defenses across held-out seeds

```sh
python -m experiments.compare_defenses \
  --config config/baseline_comparison.yaml --out results/baseline-comparison
```

The runner uses the existing synthetic workloads to compare no defense, the
device-count rule, configurable rate limits, and the two-feature Random
Forest. It fits the forest on the training seed, calibrates each active
defense against the same 1% false-positive budget on the validation seed,
and freezes the cutoffs for all five evaluation seeds. Each split includes
all three workloads. Each workload starts with fresh detector state.

Use a new output directory for each run. It contains `metrics.csv` with one
row per seed, workload, and defense, a request-level `seed-*/results.csv`
for each evaluation seed, and `run.json` with the configuration, cutoffs,
validation false-positive rates, and source revision. Missing rates and
detection times are `N/A`. The cost columns show allowed charges, attack
charges avoided, remaining attack charges, and legitimate charges avoided
separately. This experiment uses a different calibration protocol from the
report's historical frozen-model replay below.

Generate the comparison figure and a summary across seeds with the optional
plotting dependencies.

```sh
python -m pip install -r requirements-viz.txt
python -m experiments.plot_results results/baseline-comparison/metrics.csv \
  --out results/baseline-comparison/charts
```

The figure shows each seed's recall and false-positive rate alongside the
mean and range. The summary CSV reports how many seeds detected an attack
and summarizes time to first block for those seeds.

## Opt into realistic legitimate traffic

Copy `config/baseline_comparison.yaml` to a new file and replace its
`legitimate_traffic` section with the following. The same section also
works in a copy of `config/simulation_config.yaml` for the standard runner.

```yaml
legitimate_traffic:
  profile: realistic
  average_requests_per_user_per_day: 2
  busy_hours: true
  two_device_fraction: 0.3
  primary_device_probability: 0.7
  verify_probability: 0.9
  retry_probability: 0.8
  max_attempts: 2
  mean_retry_delay_seconds: 60
```

These values are the realistic defaults, with the rate of initial sessions
set by the configuration. Each user's local hour affects when a session
starts. Accounts use Adriana's synthetic country weights and can have two
devices. After a failed verification, a user may retry on the same device
and destination. The default allows one retry per session, with a delay of
30 seconds plus an exponential draw with a 60-second mean. Retries add to
the initial request volume and stop at the end of the simulation.

The selected profile applies to training, validation, and evaluation.
Synthetic attack traffic, including its geography, uses the original
population for both profiles. The standard configurations omit `profile`,
which selects `legacy` and reproduces the original traffic. Use a separate
output directory for runs with realistic traffic.

## Share synthetic destinations between traffic classes

In a copy of either configuration, add this setting under its existing
`simulation` section:

```yaml
simulation:
  shared_destinations_per_country: 100
```

The value is the number of synthetic IDs available within each destination
country. Normal and attack requests use the same pool. A destination is
mapped consistently within each seed, including for retries. The setting
changes only the destination IDs, so the original countries, message
prices, and request timing still apply. Use a separate output directory and
record the pool size for any comparison. Omit the setting to reproduce
existing results.

## Compare risk rules and both forests

Install the ML and plotting dependencies from the repository root.
Use a fresh output directory for each repeat.

```sh
python -m pip install -r requirements.txt -r requirements-ml.txt -r requirements-viz.txt
python -m experiments.compare_defenses \
  --config config/expanded_comparison.yaml --out results/expanded-comparison
python -m experiments.plot_results results/expanded-comparison/metrics.csv \
  --out results/expanded-comparison/charts
```

The expanded comparison runs no defense, device count, configurable rate
limits, Jonah's risk rules, and two Random Forests on the same requests.
It uses the realistic legitimate profile and 100 shared synthetic
destinations per country. The original forest uses prior IP and device
counts. The expanded forest adds account and destination counts over one
hour and destination-country counts over five minutes. It uses Jonah's
request history for feature extraction during both fitting and replay.
The generators currently assign matching IP and destination countries, so
the optional cross-border rule has no effect on this experiment.

The realistic generator allows at most two attempts per session. Both
forests train on base seed 100 with model seed 42. All active configurations
select cutoffs under a 1% **pooled validation** false-positive budget on base
seed 200. Those cutoffs stay fixed for base seeds 300, 400, 500, 600, and
700. All three workload families appear in each split.

The [published run](results/expanded/run.json) came from clean revision
`b3ead6c`. Its [90 metric rows](results/expanded/metrics.csv) were verified
against 2,621,598 replay decisions. The [summary](results/expanded/summary.csv)
and [chart](results/expanded/recall-and-false-positives.png) report means and
ranges across five seeds. The two-feature forest's held-out false-positive
rates ranged from 0.009% to 0.023%, and the expanded forest's ranged from
0.852% to 1.258%. All held-out rates above 1% are listed below.

| Defense | Workload | Base seed and false-positive rate |
| --- | --- | --- |
| Configurable limits | Concentrated | 300 (1.570%), 500 (1.157%), 700 (1.082%) |
| Risk rules | Concentrated | 400 (1.015%), 500 (1.043%) |
| Risk rules | Spread out | 400 (1.043%), 500 (1.112%), 600 (1.022%) |
| Expanded forest | Spread out | 300 (1.197%), 400 (1.132%), 500 (1.258%), 600 (1.202%) |
| Expanded forest | Low and slow | 400 (1.034%) |

Across all 15 workload/seed pairs, the expanded forest incurred $2,791.82
in simulated SMS charges, avoided $460.46 in attack charges, and avoided
$24.73 in legitimate charges. The two-feature forest incurred $2,902.69,
avoided $373.88 in attack charges, and avoided $0.43 in legitimate
charges. Avoided legitimate charges correspond to blocked legitimate requests.

## Plug in another scenario

`train_ml.py` supplies the current high-volume traffic. Scenario scripts can
call the same pipeline directly:

```python
from experiments.ml_pipeline import run_experiment
from experiments.train_ml import high_volume_traffic

result = run_experiment(
    train=high_volume_traffic(42),
    validation=high_volume_traffic(43),
    test=high_volume_traffic(44),  # Replace with a new scenario's OTPRequests.
)
print(result.random_forest.recall, result.device_rule.recall)
```

- Pass three independent runs of `OTPRequest` records (defined in
  `src/simulator/traffic.py`). Each must contain both legitimate
  (`is_attack=False`) and attack (`is_attack=True`) requests. The test run can use a different scenario
  to measure how the detector performs on traffic it hasn't seen.
- The pipeline sorts each run by timestamp and preserves input order for ties.
  It computes the rolling counts with fresh history for each run. Labels are
  used for training and evaluation. Both detectors get the same feature rows.
- Both thresholds are chosen on validation traffic with the same false-positive
  budget. Test metrics are computed at those thresholds, so the test
  false-positive rate can differ from the validation budget.

## Replay with a frozen model

Before changing the traffic generators, save the fitted forest and both
cutoffs once. This uses the same training and validation runs and the same
1% validation false-positive budget as the default experiment.

```sh
python -m experiments.train_ml --save-calibration results/held-out-calibration.joblib
```

Keep that file for the comparison. Pass it to the held-out runner with
the current config for a smoke test, then with the new scenario config
when it is ready. Use only a calibration file you created or trust.

```sh
python -m experiments.evaluate_holdout \
  --calibration results/held-out-calibration.joblib \
  --config config/simulation_config.yaml --out results/held-out
```

The scenario config supplies the traffic, defenses, and SMS prices. Use a
separate simulation seed (the default config's seed 42 works). When the
config selects `ml` or `device_count`, their cutoffs come from the saved
file. The runner resets request history for each scenario, prints the
same summary as `src.run`, and writes `results.csv` to the output directory.
Keep the calibration file and outputs in the ignored `results/` directory.

## First held-out results

The default runner uses independent 24-hour runs for training, validation,
and testing (run seeds 42, 43, and 44). The held-out run contains 10,000 AIT
and 19,869 legitimate requests.

| Detector | Threshold | True positives | False positives | False negatives | True negatives | Precision | Recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.05461891964731361 | 9,980 | 28 | 20 | 19,841 | 99.72% | 99.80% | 0.14% |
| Device-count rule | 2 | 9,980 | 65 | 20 | 19,804 | 99.35% | 99.80% | 0.33% |

These measurements cover the current high-volume synthetic scenario. The
two classes differ sharply in activity per device, so this run mainly
checks that the pipeline works and establishes a comparison for future
scenarios.

## Traffic sample

[`data/traffic_sample.csv`](data/traffic_sample.csv) contains 25 requests from
each class for inspection. It comes from a separate replay with 10,000 users
and seed 42 passed directly to each generator. Each class was sampled with
a fresh Python `Random(477)` after feature extraction on the full chronological
replay (legitimate requests first for timestamp ties between streams).
The CSV includes raw synthetic IDs and labels for inspection. The model
uses only the two numeric count columns.

| Prior request count | Legitimate min / median / max | AIT min / median / max |
| --- | ---: | ---: |
| Same IP, 5 minutes | 0 / 0 / 1 | 0 / 4 / 8 |
| Same device, 1 hour | 0 / 0 / 1 | 10 / 42 / 56 |

In that full replay (20,176 legitimate requests and 10,000 AIT requests), an
exploratory cutoff of four prior requests per device in one hour caught
9,960 AIT requests and flagged zero legitimate requests. That cutoff was
chosen after inspecting the replay. The held-out comparison above uses
thresholds selected separately on its validation run.
