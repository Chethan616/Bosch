# LogPulse: predictive incident intelligence

LogPulse is a multi-agent system that reads historical application and infrastructure logs, detects abnormal behaviour, finds the service that started a problem, predicts failures before they happen, and recommends what to do, with the evidence lines to back every claim.

Built for the Bosch AI hackathon problem statement "LogPulse - Predictive Incident Intelligence".

**Live demo: https://chethan616.github.io/Bosch/** (static build: every minute of each scenario is pre-computed by the agents, and the offline Advisor runs in your browser. Run it locally to get the live API and the Claude Advisor.)

![Monitor: an incident building up](docs/screenshots/cascade.png)

## The five agents

| Step | Agent | What it does |
|---|---|---|
| Understand logs | **Parser** | Turns every source into one event schema (time, service, level, template, message, latency, status) |
| Detect anomalies | **Detector** | Robust z-scores against a rolling 2-hour baseline per service; an alarm needs z of 5 or more in 3 of 4 minutes. Per dataset: LightGBM (HDFS), a text model that scores every line (BGL), a timing detector (OpenStack) |
| Correlate events | **Correlator** | Finds which service degraded first (error-rate and latency z-scores, lagged cross-correlation graph), ranks root causes with a confidence, and builds the incident's event timeline |
| Predict failures | **Predictor** | LightGBM: calibrated risk graded High / Medium / Low, time to failure, the named risk pattern (e.g. increasing latency, error spike), SHAP explanation and per-service counterfactuals |
| Recommend and advise | **Recommender + Advisor** | Runbook actions with confidence, expected recovery time and impact on dependent services; the Advisor answers questions ("Why is it failing?", "What should I do?") from the other agents' outputs and cites log line ids. Claude (tool use) when an API key is set, a deterministic offline mode otherwise |

The agents are orchestrated with **LangGraph** (`logpulse/graph.py`): one shared state, and conditional edges (the Correlator runs only when something is anomalous; the Advisor only when someone asks a question). The dashboard shows which agents ran for each minute. Events are enriched with service context (environment, version, dependencies) from `logpulse/catalog.json`.

## Day 2 checklist (milestone 3 and the end-to-end demo)

| Slide item | Where |
|---|---|
| Correlate related log events across services and time | Correlator: onset of each service's rise + lagged correlation graph (Monitor: Root-cause graph) |
| Enrich with context (service, environment, version, dependency) | `catalog.json`; Service health table, "Context" column |
| Build an event timeline | Monitor: Event timeline (first errors, sustained rises, detector alarms, risk HIGH, root cause) |
| ML models to predict incidents | Predictor (LightGBM, calibrated); BGL: LightGBM, XGBoost, logistic, GRU, ensemble |
| Identify risk patterns | Named pattern on the risk tile and in Advisor answers (increasing latency, error spike, ...) |
| Score and prioritise risks High / Medium / Low | Risk tile badge and Advisor answers |
| Remediation recommendations, next best actions | Recommended action (runbook per service and symptom) |
| Confidence and impact (expected recovery time) | Recommended action: confidence, expected recovery, impact on dependent services |
| AI Advisor Agent (LLM / rules / tools), natural-language queries | Ask the Advisor (5 tools; Claude or offline); says plainly when a metric such as CPU is not in the logs |
| Explain root cause with evidence | Advisor answers cite log line ids; Evidence panel; SHAP "Why" panel |
| Integrated workflow, simple dashboard | LangGraph agent graph; Next.js dashboard with replay |

## Results (held-out test data)

Thresholds are tuned on validation data only. Each deep model is reported next to its baseline. Splits that respect time are reported alongside random ones.

**HDFS_v1: anomalous block detection** (575,061 blocks, 2.9% anomalous)

| Model | Time-ordered split F1 | PR-AUC | Random split F1 | PR-AUC |
|---|---|---|---|---|
| **LightGBM, event counts + bigrams (deployed)** | **0.998** (P 1.000, R 0.995) | 0.9998 | **0.997** | 0.9999 |
| XGBoost, same features | 0.993 | 0.9993 | 0.996 | 0.9998 |
| BiLSTM + attention on event sequences, plus event counts | 0.996 | 0.9987 | 0.988 | 0.9993 |
| DeepLog (next-event LSTM, unsupervised) | 0.707 | 0.574 | 0.826 | 0.774 |

**BGL: alerts on a supercomputer** (4.7M lines, 214 days, 5-minute windows, last 20% of the timeline as test)

| Task | Result |
|---|---|
| Detect an alert in the current window (text model on each line, max per window) | **F1 0.987**, precision 0.994, recall 0.981, PR-AUC 0.995 (window-count LightGBM: 0.984 with the text features, 0.868 without) |
| Predict an alert in the next 30 min (base rate 5.6%), deployed LightGBM | F1 0.192, PR-AUC 0.124 (about 2x chance); other models 0.126-0.142 PR-AUC |
| Early warning per alert burst | deployed model warns 31 of 88 bursts, median lead 30 min; logistic model 47 of 88 at lower precision |
| Time to failure | MAE 29.9 min against 30.4 min for a constant guess |

**OpenStack: anomalous VM instances** (threshold fixed on a separate normal run at 0.5% false alarms)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Robust z-score on per-instance timings (deployed)** | 0.80 | 1.00 | **0.89** (4 of 4 faults ranked 1-4) |
| Dense autoencoder | 0.40 | 0.50 | 0.44 |
| Isolation Forest | 0.20 | 0.25 | 0.22 |

**Simulated multi-service cascades** (6 held-out incidents; settings chosen on validation incidents)

| Agent | Result |
|---|---|
| Detector | 6 of 6 incidents detected, median 13.5 min before the outage, 0.8 false-alarm episodes per day |
| Correlator | root cause correct for 6 of 6 incidents |
| Predictor (15-min horizon) | F1 0.888, PR-AUC 0.951, time to failure MAE 2.8 min; warned before 6 of 6 outages, median 12 min ahead |

**Advisor** (a fresh simulated set of 10 incidents never used for training or tuning; 100 questions 5 minutes before each outage, 78 at quiet times; scored automatically by `train/eval_advisor.py`)

| Check | Offline Advisor |
|---|---|
| Root cause named correctly | 100% |
| Cited log lines that exist, belong to an anomalous service and are from the last 10 minutes | 100% (120 citations) |
| Correct runbook action, with confidence and recovery time | 100% |
| Risk level consistent with the Predictor; warned before the outage | 100%; 100% |
| False alarms at quiet times; invented service names | 0%; 0 |

The offline Advisor writes its answers directly from the agents' data, so these scores mostly confirm that the agents are right and the answers are wired to them. The same script scores the Claude Advisor (`python train/eval_advisor.py --claude`, needs `ANTHROPIC_API_KEY`); that run has not been done yet.

Full numbers: `outputs/metrics/*.json`, the notebooks, or the "Models & metrics" page.

### Honesty notes

- **HDFS drifts over time.** Late blocks stop showing the "Served block" step (workload change), and the last blocks miss "Deleting block" because the log ends. A model trained on early blocks flags every late normal block (time-ordered F1 below 0.1). LogPulse drops features whose share among normal blocks shifts between the training and validation periods; the test period is never used for this. The drift cut-off (0.2) was compared on test with two others (0.1 and 0.05, F1 0.996 and 0.952); 0.2 was kept because it drops the fewest features. Giving the BiLSTM the event counts raised its time-ordered F1 from 0.938 to 0.996 but lowered its random-split F1 from 0.994 to 0.988.
- **BGL alerts are hard to predict.** 77% of five-minute windows contain no log lines, and fewer than 7% of alert bursts have any warning-level line in the 30 minutes before. Detecting an alert in the current window is reliable once each line's words are scored (80% of test lines use a message type that never appears in training, so template-id features alone miss alerts); predicting one 30 minutes ahead is modestly better than chance, and the time-to-failure estimate is no better than a constant guess.
- **OpenStack has 4 labelled faults.** Treat its numbers as a sanity check. The deployed detector was chosen before looking at test results.
- **Root cause and outage prediction across services are validated on simulated cascades**, because the public logs contain no labelled multi-service failures. The simulator injects a precursor ramp, an outage, a downstream cascade and decoy spikes. Detector, Correlator and Predictor settings were chosen on validation incidents; the dashboard replays a simulated day the models never saw. The service catalog (environment, version, dependencies) is illustrative.

## Notebooks (executed, with results)

| Notebook | Contents |
|---|---|
| `notebooks/01_data_exploration.ipynb` | Log formats, services, levels, alert bursts, VM timings |
| `notebooks/02_hdfs_anomaly_detection.ipynb` | Model comparison on both splits, drift analysis |
| `notebooks/03_bgl_alert_prediction.ipynb` | Text-model detector, prediction models, risk vs actual alerts |
| `notebooks/04_openstack_instances.ipynb` | Instance detectors and the flagged VMs |
| `notebooks/05_agents_end_to_end.ipynb` | The LangGraph agent graph on an unseen incident: correlation, timeline, prediction, explanation, recommendation, Advisor answers |

Rebuild them with `python scripts/make_notebooks.py`. Training logs are in `outputs/*.log`; dashboard screenshots in `docs/screenshots/`.

## Run it

### Docker (recommended)

```bash
docker compose up --build
# dashboard: http://localhost:3000   API: http://localhost:8000/docs
```

Trained models, metrics and dashboard scenarios are committed, so this works without downloading any data. To let the Advisor use Claude, set `ANTHROPIC_API_KEY` before `docker compose up`.

### Local

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000
cd web && npm install && npm run dev        # http://localhost:3000
```

### GitHub Pages (static demo)

```bash
./scripts/deploy_pages.sh                   # exports every snapshot as JSON, builds web/out, pushes gh-pages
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
  graph.py         LangGraph orchestration of the agents (shared state, conditional edges)
  schema.py        event schema (data contract)
  loaders.py       Loghub structured CSV loaders (2k samples)
  openstack.py     full OpenStack parser    bgl.py  full BGL parser, line text model, window features
  templating.py    regex template miner     features.py  per-service window features
  detector.py      Detector agent           correlator.py  Correlator agent
  predictor.py     Predictor agent          advisor.py  Advisor agent (Claude tool use + offline)
  enrich.py        context, risk patterns, impact, event timeline
  pipeline.py      Scenario: runs Parser + Detector once; snapshot(t) runs the agent graph
  synth.py         labelled multi-service cascade simulator
  models/seq.py    BiLSTM + attention, DeepLog (PyTorch)
  runbook.json     service + symptom -> actions and expected recovery time
  catalog.json     service context: environment, version, dependencies
train/           train_hdfs.py, train_bgl.py, train_openstack.py, build_demo.py, eval_advisor.py
api/main.py      FastAPI
web/             Next.js dashboard (also builds as a static site for GitHub Pages)
notebooks/       executed notebooks with results
models/          trained models          outputs/  metrics, scenarios, training logs
scripts/         get_data, train_all, make_notebooks, export_static, deploy_pages
```

## Five-minute demo

1. **Problem (0:00).** Engineers read logs after the outage. LogPulse reads them before.
2. **Detect (0:30).** Monitor, "Multi-service cascade", jump to incident 2, press Replay: anomaly scores rise about 15 minutes before the outage; "Agents run" shows the LangGraph steps.
3. **Correlate (1:30).** The root-cause graph and the event timeline show which service degraded first and how it spread; Service health shows each service's context and dependencies.
4. **Predict (2:30).** Risk goes High with an estimated time to failure and a named pattern; the explanation panel shows the signals that drove it and the counterfactual.
5. **Advise (3:30).** Ask "What should I do?": runbook actions, confidence, expected recovery time, impact on dependent services, with cited log lines.
6. **Benchmark (4:30).** Models & metrics: HDFS on a time-ordered split next to the baselines, BGL and OpenStack as they are, and the Advisor evaluation.
