# Project status

## Available now

- [x] The simulator replays three synthetic workloads with independent defense state. The configurable rate limiter supports IP, account, device, and destination keys. [Rate-limit commands](experiments/README.md#compare-configurable-rate-limits)
- [x] The current baseline compares four configurations across five held-out seeds and uses a common validation false-positive budget for the active defenses. [Baseline commands and charts](experiments/README.md#compare-defenses-across-held-out-seeds)
- [x] The original report used a frozen calibration from `53b0479` and evaluation workloads from `e4f417d`. Keep these revisions when reproducing that snapshot. [Frozen-model replay](experiments/README.md#replay-with-a-frozen-model)
- [x] William prepared the Random Forest interface for an ordered feature list and a fresh extractor per replay. The default forest still uses IP and device counts.
- [x] Adriana's realistic legitimate traffic profile adds local busy hours, optional second devices, and occasional retries after failed verification. [Realistic profile configuration](experiments/README.md#opt-into-realistic-legitimate-traffic)
- [x] William ran the five-seed benchmark on the realistic profile and added it to the report. [Benchmark results](experiments/results/realistic) · [Report source](report/draft_report.tex)
- [x] The simulator can assign both traffic classes to shared synthetic destination pools. [Pool configuration](experiments/README.md#share-synthetic-destinations-between-traffic-classes)

## Remaining work and ownership

- [ ] **Jonah** — Add standalone risk scoring and behavioral features.
- [ ] **William** — Integrate the work and run the five-seed comparison with no defense, device count, configurable limits, risk rules, the two-feature forest, and the expanded forest. Regenerate the charts and update the report from the measured results.

The dashboard, adaptive scenario, and attacker-profit model are deferred. All traffic and destinations remain synthetic.
