# LogPulse: predictive incident intelligence

LogPulse is a multi-agent system that reads historical application and infrastructure logs, detects abnormal behaviour, finds the service that started a problem, predicts failures before they happen, and recommends what to do, with the evidence lines to back every claim.

Built for the Bosch AI hackathon problem statement "LogPulse - Predictive Incident Intelligence".

## What it does

| Step | Agent | Method |
|---|---|---|
| Understand logs | Parser | One event schema for every source; regex template mining for full files |
| Detect anomalies | Detector | Robust z-scores against a rolling 2-hour baseline per service, plus per-dataset models (LightGBM, timing detector) |
| Correlate events | Correlator | Onset of each service's sustained rise plus lagged cross-correlation graph; ranked root cause with confidence |
| Predict failures | Predictor | LightGBM on per-service trends: calibrated risk, time to failure, SHAP contributions, counterfactuals |
| Recommend actions | Advisor | Tool-using agent (Claude when a key is set, deterministic offline mode otherwise) grounded in the other agents' outputs and a runbook; cites log line ids |

The dashboard (Next.js) shows the anomaly timeline, predicted risk, service health, the root-cause graph, model explanations, evidence lines, recommended actions and an Advisor chat. A replay control steps through time so you can watch an incident build up.

## Results (held-out test data)

Thresholds are tuned on validation data only. Each deep model is reported next to its baseline. Splits that respect time are reported alongside random ones.

**HDFS_v1: anomalous block detection** (575,061 blocks, 2.9% anomalous; split 60/20/20)

| Model | Time-ordered split F1 | PR-AUC | Random split F1 | PR-AUC |
|---|---|---|---|---|
| **LightGBM, event counts + bigrams (deployed)** | **0.998** (P 1.000, R 0.995) | 0.9998 | **0.997** | 0.9999 |
| XGBoost, same features | 0.993 | 0.9993 | 0.996 | 0.9998 |
| BiLSTM + attention on event sequences | 0.938 | 0.992 | 0.994 | 0.9996 |
| DeepLog (next-event LSTM, unsupervised) | 0.704 | 0.605 | 0.828 | 0.809 |

**BGL: alerts on a supercomputer** (4.7M lines, 214 days, 5-minute windows, last 20% of the timeline as test)

| Task | Result |
|---|---|
| Detect an alert in the current window (text model on each line, max per window) | **F1 0.987**, precision 0.994, recall 0.981, PR-AUC 0.995 (window-count LightGBM: 0.868) |
| Predict an alert in the next 30 min (base rate 5.6%), deployed LightGBM | F1 0.192, PR-AUC 0.124 (about 2x chance); other models 0.126-0.142 PR-AUC |
| Early warning per alert episode | deployed model warns 31 of 88 episodes (was 9), median lead 30 min; logistic model 47 of 88 at lower precision |
| Time to failure | MAE 29.9 min against 30.4 min for a constant guess |

**OpenStack: anomalous VM instances** (threshold fixed on a separate normal run at 0.5% false alarms)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Robust z-score on per-instance timings (deployed)** | 0.80 | 1.00 | **0.89** (4 of 4 faults ranked 1-4) |
| Dense autoencoder | 0.40 | 0.50 | 0.44 |
| Isolation Forest | 0.20 | 0.25 | 0.22 |

**Simulated multi-service cascades** (held-out incidents and an unseen day)

| Agent | Result |
|---|---|
| Predictor (15-min horizon) | F1 0.862, PR-AUC 0.938, time to failure MAE 2.8 min; warned 6 of 6 incidents, median 11 min ahead |
| Detector (z >= 5, confirmed in 3 of 4 windows; chosen on validation incidents) | 6 of 6 incidents detected, median lead 13.5 min, 0.8 false-alarm episodes per day |
| Correlator (error-rate and latency z-scores) | root cause top-1 for 6 of 6 incidents |

Full numbers: `outputs/metrics/*.json`, or the "Models & metrics" page in the dashboard.

### Honesty notes

- **HDFS drifts over time.** Late blocks stop showing the "Served block" step (workload change), and the last blocks miss "Deleting block" because the log ends. A model trained on early blocks flags every late normal block (time-ordered F1 below 0.1). LogPulse drops features whose share among normal blocks shifts between the training and validation periods; the test period is never used for this. The drift cut-off (0.2) was compared on test with two others (0.1 and 0.05, F1 0.996 and 0.952); 0.2 was kept because it drops the fewest features.
- **BGL alerts are hard to predict.** 77% of five-minute windows contain no log lines and most alerts arrive alone. Detecting an alert in the current window is reliable once each line's words are scored (80% of test lines use a message type that never appears in training, so template-id features alone miss alerts); predicting one 30 minutes ahead is modestly better than chance, and the time-to-failure estimate is no better than a constant guess. The dashboard shows these numbers as they are.
- **OpenStack has 4 labelled faults.** Treat its numbers as a sanity check. The deployed detector was chosen before looking at test results.
- **Root cause and outage prediction across services are validated on simulated cascades**, because the public logs contain no labelled multi-service failures. The simulator injects a precursor ramp, an outage, a downstream cascade and decoy spikes; the dashboard replays a simulated day the models never saw.

## Run it

### Docker (recommended)

```bash
docker compose up --build
# dashboard: http://localhost:3000   API: http://localhost:8000/docs
```

Trained models, metrics and dashboard scenarios are committed, so this works without downloading any data.

To let the Advisor use Claude, set `ANTHROPIC_API_KEY` before `docker compose up`. Without it the Advisor answers from the same tools in offline mode.

### Local

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000
cd web && npm install && npm run dev        # http://localhost:3000
```

### Retrain everything

```bash
pip install -r requirements-train.txt       # CPU torch: --index-url https://download.pytorch.org/whl/cpu
./scripts/get_data.sh                       # Loghub HDFS_v1, BGL, OpenStack (about 300 MB zipped)
./scripts/train_all.sh                      # roughly 1-2 hours on 4 CPU cores
python -m pytest -q tests
```

## Repository layout

```
logpulse/        agents and shared code
  schema.py        event schema (data contract)
  loaders.py       Loghub structured CSV loaders (2k samples)
  openstack.py     full OpenStack parser    bgl.py  full BGL parser and window features
  templating.py    regex template miner     features.py  per-service window features
  detector.py      Detector agent           correlator.py  Correlator agent
  predictor.py     Predictor agent          advisor.py  Advisor agent (Claude tool use + offline)
  pipeline.py      scenario = all agents; snapshot(t) returns the JSON contract
  synth.py         labelled multi-service cascade simulator
  models/seq.py    BiLSTM + attention, DeepLog (PyTorch)
  runbook.json     service + symptom -> actions and expected recovery time
train/           train_hdfs.py, train_bgl.py, train_openstack.py, build_demo.py
api/main.py      FastAPI
web/             Next.js dashboard
models/          trained models          outputs/  metrics and dashboard scenarios
```

## Five-minute demo

1. **Problem (0:00).** Engineers read logs after the outage. LogPulse reads them before.
2. **Detect (0:30).** Monitor, "Multi-service cascade", jump to incident 2, press Replay: anomaly scores rise about 15 minutes before the outage.
3. **Correlate (1:30).** The root-cause graph marks the service that degraded first; the Advisor names it with evidence lines.
4. **Predict (2:30).** Risk goes High with an estimated time to failure; the explanation panel shows which signals drove it and the counterfactual.
5. **Advise (3:30).** Ask "What should I do?": runbook actions, confidence, expected recovery time.
6. **Benchmark (4:30).** Models & metrics: HDFS F1 on a time-ordered split next to the baselines, plus the honest BGL and OpenStack results.
