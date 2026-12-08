"""Build and execute the notebooks in notebooks/ (outputs are saved inside each .ipynb).

    python scripts/make_notebooks.py          # needs the trained models/outputs; raw data optional

Cells that need the raw Loghub data (data/raw, see scripts/get_data.sh) skip themselves when
it is missing, so the notebooks also run from a fresh clone.
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 90)
# Bosch-style chart defaults: categorical blue, orange, purple, green; red only for alerts/status
BLUE, ORANGE, PURPLE, GREEN, RED, DARK = "#007BC0", "#E17A00", "#9E2896", "#00884A", "#E20015", "#004975"
plt.rcParams.update({"figure.figsize": (10, 3.6), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E0E2E5", "grid.linewidth": 0.6, "axes.edgecolor": "#71767C",
                     "font.size": 10, "lines.linewidth": 1.6})
METRICS = {p.stem: json.loads(p.read_text()) for p in (ROOT / "outputs/metrics").glob("*.json")}
RAW = ROOT / "data/raw"
print("metrics:", sorted(METRICS))'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {
    "01_data_exploration.ipynb": [
        md("""# 1. Data exploration (Day 1, milestone 1)
Load each Loghub dataset, understand the log format, and find the key services, events and metrics.
Datasets: **HDFS_v1** (block-level anomaly labels), **BGL** (supercomputer RAS log with alert labels),
**OpenStack** (cloud control plane with 4 injected VM faults). Full data: `scripts/get_data.sh`."""),
        code(SETUP),
        md("## Log formats (Loghub 2k samples, already parsed into fields)"),
        code('''for name in ["HDFS", "BGL", "OpenStack"]:
    p = RAW / f"{name}_2k.log_structured.csv"
    if p.exists():
        d = pd.read_csv(p)
        print(f"\\n{name}: {len(d)} lines, columns: {list(d.columns)}")
        display(d.head(3))
    else:
        print(name, "sample not downloaded")'''),
        md("## OpenStack: services, levels and the VM timing that reveals faults"),
        code('''p = RAW / "openstack/openstack_events.parquet"
p = p if p.exists() else ROOT / "data/processed/openstack_events.parquet"
if p.exists():
    os_ev = pd.read_parquet(p)
    print(len(os_ev), "lines;", os_ev["instance"].nunique(), "VM instances;", int(os_ev.drop_duplicates("instance")["bad_instance"].sum()), "faulty")
    display(pd.crosstab(os_ev["service"], os_ev["level"]))
    spawn = os_ev[os_ev["message"].str.contains("Took .* seconds to spawn", regex=True, na=False)].copy()
    spawn["secs"] = spawn["message"].str.extract(r"Took ([\\d.]+) seconds")[0].astype(float)
    fig, ax = plt.subplots()
    ax.hist(spawn.loc[~spawn["bad_instance"], "secs"], bins=40, color=BLUE, label="normal VMs")
    ax.hist(spawn.loc[spawn["bad_instance"], "secs"], bins=10, color=RED, label="injected faults")
    ax.set_xlabel("seconds to spawn a VM"); ax.set_ylabel("VMs"); ax.legend(frameon=False)
    ax.set_title("OpenStack: faulty VMs spawn far slower than normal ones", loc="left"); plt.show()
else:
    print("OpenStack data not downloaded")'''),
        md("## BGL: alerts over 214 days"),
        code('''p = ROOT / "data/processed/bgl_events.parquet"
if p.exists():
    bgl = pd.read_parquet(p, columns=["ts", "level", "component", "alert", "label"])
    print(f"{len(bgl):,} lines, {bgl['alert'].mean():.1%} alert lines, {bgl['label'].nunique() - 1} alert categories")
    display(bgl.loc[bgl["alert"], "label"].value_counts().head(8).rename("alert lines"))
    daily = bgl.set_index("ts").resample("1D")["alert"].agg(["size", "sum"])
    fig, ax = plt.subplots()
    ax.plot(daily.index, daily["size"], color=BLUE, label="log lines per day")
    ax.plot(daily.index, daily["sum"], color=RED, label="alert lines per day")
    ax.set_yscale("log"); ax.legend(frameon=False); ax.set_title("BGL: alerts arrive in bursts", loc="left"); plt.show()
    w = bgl["ts"].dt.floor("5min").value_counts()
    full = pd.date_range(bgl["ts"].min().floor("5min"), bgl["ts"].max(), freq="5min")
    print(f"5-minute windows with no log lines at all: {1 - len(w) / len(full):.0%}")
else:
    print("BGL not parsed yet (train/train_bgl.py parses and caches it)")'''),
        md("## HDFS: block sessions and their event sequences"),
        code('''p = RAW / "hdfs/preprocessed/Event_traces.csv"
if p.exists():
    tr = pd.read_csv(p, usecols=["BlockId", "Label", "Features"])
    tr["n_events"] = tr["Features"].str.count("E")
    print(f"{len(tr):,} blocks, {(tr['Label'] != 'Success').mean():.1%} anomalous")
    display(tr.groupby(tr["Label"] != "Success")["n_events"].describe().rename(index={False: "normal", True: "anomalous"}))
else:
    print("HDFS traces not downloaded")'''),
        md("""**Takeaways.** HDFS has labelled sessions (good for supervised detection). BGL has time-stamped alerts
(good for prediction over time, but most windows are empty). OpenStack's faults show up in timings, not
error lines. None contains labelled failures that spread across services, which is why LogPulse also uses a
labelled simulator for root cause and outage prediction (notebook 5)."""),
    ],
    "02_hdfs_anomaly_detection.ipynb": [
        md("""# 2. HDFS anomaly detection (Day 1, milestone 2)
Is a block's event sequence anomalous? Models: LightGBM and XGBoost on event counts and bigrams,
a BiLSTM with attention that also reads the event counts, and DeepLog (unsupervised next-event LSTM).
Two splits: random (comparable with papers) and **time-ordered** (train on the past, test on the future).
Thresholds are tuned on validation only. Training: `train/train_hdfs.py`."""),
        code(SETUP),
        code('''h = METRICS["hdfs"]
rows = []
for split in ("chronological", "random"):
    for m, v in h["splits"][split].items():
        if not m.startswith("_"):
            t = v["test"]; rows.append(dict(split=split, model=m, precision=t["precision"], recall=t["recall"], f1=t["f1"], pr_auc=t["pr_auc"], fp=t["fp"], fn=t["fn"]))
res = pd.DataFrame(rows); print("deployed:", h["selected"]); res'''),
        code('''fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for ax, split in zip(axes, ("chronological", "random")):
    r = res[res.split == split].sort_values("f1")
    ax.barh(r.model, r.f1, color=[BLUE if m == h["selected"] else "#C1C7CC" for m in r.model], height=0.6)
    for y, v in enumerate(r.f1): ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.6, 1.05); ax.set_title(f"F1, {split} split", loc="left")
plt.tight_layout(); plt.show()'''),
        md("""## Concept drift on the time-ordered split
Late blocks stop showing some steps (e.g. "Served block") and the last blocks miss "Deleting block" because
the log ends. Features whose share among **normal** blocks moves more than 0.2 between train and validation
are dropped (the test period is never used for this)."""),
        code('''d = h["splits"]["chronological"]["_drift"]
print("dropped events:", d["dropped_events"], "| features kept:", d["kept_features"], "| threshold:", d["threshold"])'''),
        code('''p = RAW / "hdfs/preprocessed/Event_traces.csv"
if p.exists():
    tr = pd.read_csv(p, usecols=["Label", "Features"])
    n = len(tr); a, b = int(n * .7), int(n * .8)
    normal = tr["Label"] == "Success"
    share = {}
    for e in ["E3", "E4", "E5", "E9", "E11", "E22", "E26"]:
        has = tr["Features"].str.contains(rf"\\b{e}\\b", regex=True)
        share[e] = [has[:a][normal[:a]].mean(), has[a:b][normal[a:b]].mean(), has[b:][normal[b:]].mean()]
    display(pd.DataFrame(share, index=["train", "validation", "test"]).T.round(3).rename_axis("event (share of normal blocks)"))
else:
    print("HDFS traces not downloaded; drift table skipped")'''),
        md("""**Result.** The deployed LightGBM reaches F1 about 0.998 on the time-ordered split with no false alarms;
the BiLSTM that also reads event counts reaches about 0.996. DeepLog, which never sees labels, is far behind."""),
    ],
    "03_bgl_alert_prediction.ipynb": [
        md("""# 3. BGL: detecting and predicting alerts (Day 2, milestone 3)
Two tasks on 5-minute windows of the BlueGene/L log (time-ordered split 60/20/20):
1. **Detect**: does this window contain an alert? A text model scores every line from its words.
2. **Predict**: will an alert happen in the next 30 minutes? LightGBM, XGBoost, logistic regression, GRU, ensemble.
Training: `train/train_bgl.py`. The per-line alert label is only ever a target, never an input."""),
        code(SETUP),
        code('''b = METRICS["bgl"]
det = pd.DataFrame({k: v for k, v in b["detection"]["candidates"].items()}).T[["precision", "recall", "f1", "pr_auc"]]
print("detector selected on validation:", b["detection"]["model"]); det'''),
        md("""Why the text model: 80% of test lines use a message type that never appears in the training period, so
features keyed on template ids miss new alert types. Words (`data TLB error`, `FATAL`, `KERNEL`) carry over."""),
        code('''import joblib
meta = joblib.load(ROOT / "models/bgl.joblib")
sc = meta["line_scorer"]
demo = pd.DataFrame({"level": ["FATAL", "INFO", "INFO", "FATAL", "ERROR"],
                     "component": ["KERNEL", "KERNEL", "APP", "APP", "MMCS"],
                     "template": ["data TLB error interrupt", "generating core.<*>", "ciod: generated <*> core files for program <PATH>",
                                  "ciod: failed to read message prefix on control stream (CioStream socket to <IP>", "idoproxydb hit ASSERT condition"]})
demo["alert_likeness"] = sc.score(demo).round(3); demo'''),
        code('''m = pd.DataFrame({k: dict(**{x: v["test"][x] for x in ("precision", "recall", "f1", "pr_auc")}, warned=f"{v['lead']['warned']}/{v['lead']['episodes']}")
                  for k, v in b["models"].items()}).T
base = b["models"][b["selected"]]["test"]["positives"] / b["models"][b["selected"]]["test"]["n"]
print(f"prediction (alert in next 30 min), base rate {base:.1%}; deployed: {b['selected']}"); m'''),
        code('''tl = pd.read_parquet(ROOT / "outputs/bgl_test_timeline.parquet")
seg = tl[(tl.ts >= "2005-11-24") & (tl.ts < "2005-11-27")]
fig, ax = plt.subplots(figsize=(11, 3.4))
for t in seg.ts[seg.alerts > 0]: ax.axvspan(t, t + pd.Timedelta(minutes=5), color=RED, alpha=0.15, lw=0)
ax.plot(seg.ts, seg.risk, color=DARK, label="predicted risk (next 30 min)")
ax.axhline(meta["calibrated_threshold"], color="#71767C", lw=1, ls="--", label="alarm threshold")
ax.set_ylim(0, 1); ax.legend(frameon=False, loc="upper right"); ax.set_title("Three test days: risk vs actual alerts (red)", loc="left"); plt.show()'''),
        code('''print("time to failure (windows within 2 h of an alert):", b["time_to_failure"])'''),
        md("""**Result.** Detection is reliable (F1 about 0.99). Prediction 30 minutes ahead is about 2x better than chance:
under 7% of alert bursts have any warning-level line in the 30 minutes before, so the logs rarely contain a
precursor. The deployed model warns before about a third of alert bursts. Reported as is."""),
    ],
    "04_openstack_instances.ipynb": [
        md("""# 4. OpenStack: finding faulty VM instances
Per-instance features (spawn, build, destroy and network timings, gaps between lifecycle steps).
Fitted on the normal1 run, alarm threshold fixed on normal2 (0.5% false alarms), tested on the abnormal
run with 4 injected faults. Training: `train/train_openstack.py`."""),
        code(SETUP),
        code('''o = METRICS["openstack"]
print(o["train"], "|", o["threshold_set_on"], "|", o["test"])
pd.DataFrame({k: {x: v[x] for x in ("precision", "recall", "f1", "pr_auc", "tp", "fp", "fn")} | {"fault ranks": v["bad_ranks"]}
              for k, v in o["models"].items()}).T'''),
        code('''import joblib
sc = joblib.load(ROOT / "outputs/scenarios/openstack.joblib")
inst = pd.DataFrame(sc.instance_anomalies)
inst[["instance", "t1", "score", "reason"]] if len(inst) else "no instance anomalies"'''),
        md("""**Result.** The robust z-score on timings catches all 4 faults (ranked 1 to 4 of 198) with one false alarm.
With only 4 positives this is a sanity check, not a benchmark; the detector was chosen before looking at test."""),
    ],
    "05_agents_end_to_end.ipynb": [
        md("""# 5. The five agents end to end (Day 2: correlate, predict, recommend, advise)
LangGraph runs the agents for a chosen minute: **Detector → Correlator → Predictor → Recommender → Advisor**.
The Parser and the Detector's statistics run once over the whole log when the scenario is built.
Data: a simulated OpenStack day with injected failure cascades that no model was trained on."""),
        code(SETUP + '''
import os; os.environ["LOGPULSE_OFFLINE"] = "1"   # offline Advisor (set ANTHROPIC_API_KEY and remove this for Claude)
import joblib
from logpulse import graph
sc = joblib.load(ROOT / "outputs/scenarios/cascade.joblib")
print(graph.mermaid())'''),
        md("## Run the graph 5 minutes before an outage"),
        code('''inc = sc.incidents.iloc[1]
t = inc.outage_start_ts - pd.Timedelta(minutes=5)
state = graph.run(sc, sc.nearest(t), question="What should I do?")
snap = graph.to_snapshot(state)
print("true root cause:", inc.root, "| agents run:", " -> ".join(state["trace"]))
pd.DataFrame(snap["services"])[["service", "is_anomaly", "anomaly_score", "top_metric", "lat_p95_x", "error_rate_x"]]'''),
        md("### Correlator: root cause, dependency edges and the event timeline"),
        code('''c = snap["correlation"]
print("root cause:", c["root_cause"], "confidence", c["confidence"])
display(pd.DataFrame(c["edges"]).sort_values("corr", ascending=False).head(5))
pd.DataFrame(snap["event_timeline"])'''),
        md("### Predictor: risk, pattern, explanation and counterfactual"),
        code('''p = snap["prediction"]
print(f"risk {p['risk']:.2f} ({p['risk_level']}), time to failure ~{p['time_to_failure_min']} min, pattern: {p['patterns']}")
display(pd.DataFrame(p["top_features"]))
pd.DataFrame(p["counterfactuals"])'''),
        md("### Recommender and Advisor"),
        code('''r = snap["recommendation"]
print("target:", r["service"], "(", r["symptom"], ")"); [print(f"  {i + 1}. {a}") for i, a in enumerate(r["actions"])]
print("confidence", r["confidence"], "| expected recovery", r["expected_recovery_min"], "min | impact:", r["impact"]["summary"])
print("\\nAdvisor:", state["answer"]["answer"])'''),
        code('''for q in ["Why is it failing?", "Which service is the root cause?", "Why is CPU high?"]:
    a, _ = sc.ask(q, t)
    print(f"Q: {q}\\nA: {a['answer']}\\n")'''),
        md("## The whole simulated day"),
        code('''tl = sc.timeline()
ts = pd.to_datetime(tl["t"])
fig, ax = plt.subplots(figsize=(11, 3.4))
for i in tl["incidents"]: ax.axvspan(pd.Timestamp(i["start"]), pd.Timestamp(i["end"]), color=RED, alpha=0.15, lw=0)
ax.plot(ts, tl["risk"], color=DARK, label="predicted outage risk (next 15 min)")
ax.axhline(0.6, color="#71767C", lw=1, ls="--", label="HIGH")
ax.set_ylim(0, 1.02); ax.legend(frameon=False, loc="upper left"); ax.set_title("Risk rises before each outage (red)", loc="left"); plt.show()'''),
        md("## Scores: agents on held-out simulated incidents, and the Advisor evaluation"),
        code('''s = METRICS["synthetic"]
print("detector:", s["detection"]); print("root cause:", s["root_cause"]); print("predictor:", {k: s["prediction"][k] for k in ("f1", "pr_auc", "ttf_mae_min")}, s["prediction_lead"])
a = METRICS["advisor"]["modes"]["offline"]
pd.Series({k: a[k] for k in ("questions", "root_cause_correct", "citation_precision", "action_correct", "confidence_and_recovery",
                             "risk_consistent", "warned_before_outage", "hallucinated_service_names", "quiet_questions", "quiet_false_alarm_rate")})'''),
    ],
}


def main():
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
        nbf.write(nb, NB / name)
        print("executed", name, flush=True)


if __name__ == "__main__":
    main()
