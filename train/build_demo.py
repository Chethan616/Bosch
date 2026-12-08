"""Build the dashboard scenarios and the multi-service (synthetic) metrics.

1. Multi-service cascade (synthetic, labelled): train the Predictor on 6 simulated days
   (chronological 60/20/20), evaluate detection lead time, root-cause accuracy, prediction.
   The dashboard replays a separate, unseen simulated day.
2. OpenStack real run: the abnormal log with the trained instance detector.
3. BGL: risk timeline over the held-out test period (from train_bgl.py).
"""
import json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from logpulse.synth import generate
from logpulse.pipeline import Scenario
from logpulse.predictor import PredictorAgent, predictor_features, targets
from logpulse.detector import DetectorAgent
from logpulse.features import window_features
from logpulse.correlator import CorrelatorAgent
from logpulse.metrics import best_threshold, report
from logpulse.os_features import instance_features

OUT = ROOT / "outputs"; (OUT / "scenarios").mkdir(parents=True, exist_ok=True)


def synthetic():
    ev, inc = generate(days=6, n_incidents=32, seed=11)
    det = DetectorAgent().run(window_features(ev))
    X = predictor_features(det)
    y, ttf, during = targets(X.index, inc)
    n = len(X); t = np.arange(n)
    tr = (t < n * .6) & ~during; va = (t >= n * .6) & (t < n * .8) & ~during; te = (t >= n * .8) & ~during
    P = PredictorAgent().fit(X, y, ttf, tr, va)
    pv, pt = P.predict(X[va]), P.predict(X[te]); thr = best_threshold(y[va], pv)
    pred = report(y[te], pt, thr)
    near = te & (ttf <= 15)
    pred["ttf_mae_min"] = round(float(np.mean(np.abs(np.minimum(P.ttf(X[near]), 60) - ttf[near]))), 2)
    # lead time + root cause on test incidents
    test_start = X.index[int(n * .8)]
    a = det["is_anomaly"].unstack("service").any(axis=1)
    risk = pd.Series(P.predict(X), index=X.index)
    corr = CorrelatorAgent(); leads, pleads, top1, top3 = [], [], 0, 0
    tinc = inc[inc.precursor_start_ts >= test_start]
    for r in tinc.itertuples():
        w = a[r.precursor_start_ts - pd.Timedelta(minutes=10):r.outage_start_ts]
        f = w[w].index.min()
        leads.append((r.outage_start_ts - f).total_seconds() / 60 if pd.notna(f) else 0)
        pw = risk[r.outage_start_ts - pd.Timedelta(minutes=30):r.outage_start_ts - pd.Timedelta(minutes=1)]
        pf = pw[pw >= thr].index.min()
        pleads.append((r.outage_start_ts - pf).total_seconds() / 60 if pd.notna(pf) else 0)
        res = corr.run(det, r.outage_start_ts - pd.Timedelta(minutes=5))
        names = [x["service"] for x in res["ranking"]]
        top1 += res["root_cause"] == r.root; top3 += r.root in names[:3]
    # false alarms: confirmed anomaly windows outside any incident precursor/outage (test period)
    m = pd.Series(False, index=a.index)
    for r in inc.itertuples():
        m[r.precursor_start_ts - pd.Timedelta(minutes=5):r.outage_end_ts + pd.Timedelta(minutes=5)] = True
    tp_mask = a.index >= test_start
    fa_episodes = int(((a & ~m & tp_mask).astype(int).diff() == 1).sum())
    days = (a.index[-1] - test_start).total_seconds() / 86400
    metrics = dict(dataset="Synthetic multi-service cascades (OpenStack-style, labelled)",
                   test_incidents=int(len(tinc)), prediction_horizon_min=15, prediction=pred,
                   detection=dict(incidents_detected=int(sum(l > 0 for l in leads)), median_lead_min=float(np.median(leads)),
                                  false_alarm_episodes_per_day=round(fa_episodes / days, 1)),
                   prediction_lead=dict(incidents_warned=int(sum(l > 0 for l in pleads)), median_lead_min=float(np.median(pleads))),
                   root_cause=dict(top1=int(top1), top3=int(top3), of=int(len(tinc))),
                   note="Synthetic data: injected precursor ramp -> outage with downstream cascade and decoys.")
    (OUT / "metrics/synthetic.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=1))
    joblib.dump(P, ROOT / "models/synthetic_predictor.joblib")
    # unseen demo day
    ev2, inc2 = generate(days=1, n_incidents=5, seed=3)
    sc = Scenario("cascade", "Multi-service cascade", ev2, inc2, predictor=P,
                  description="Simulated OpenStack control plane with injected failure cascades (unseen day).")
    sc.threshold = thr
    joblib.dump(sc, OUT / "scenarios/cascade.joblib")


NAMES = {"spawn_s": "VM spawn took", "build_s": "VM build took", "destroy_s": "VM destroy took",
         "dealloc_s": "network deallocation took", "lifetime_s": "instance lifecycle took",
         "max_gap_s": "longest pause between lifecycle steps was"}


def _reason(col, v, med):
    return f"{NAMES.get(col, col)} {v:.1f}s (normal {med:.1f}s, {v / max(med, 1e-3):.1f}x)"


def openstack_real():
    d = pd.read_parquet(ROOT / "data/processed/openstack_events.parquet")
    m = joblib.load(ROOT / "models/openstack.joblib")
    F, meta, _ = instance_features(d, m["top"])
    rz = m["models"]["robust_z"]
    z = ((F[m["tcols"]] - rz["med"]) / rz["mad"]).clip(lower=0)
    score = z.max(axis=1)
    ab = d[d["part"] == "abnormal"].copy()
    sc = Scenario("openstack", "OpenStack (real abnormal run)", ab, None, predictor=None,
                  description="Real Loghub OpenStack log with 4 injected VM faults (slow spawns).")
    inst = []
    for i in score[(score >= rz["thr"]) & (meta["part"] == "abnormal")].index:
        top = z.loc[i].idxmax()
        lines = ab[(ab["instance"] == i) & ab["message"].str.contains("Took")]
        inst.append(dict(instance=i, score=round(float(score[i]), 1), t0=str(meta.loc[i, "t0"]), t1=str(meta.loc[i, "t1"]),
                         labelled_fault=bool(meta.loc[i, "bad"]),
                         reason=_reason(top, F.loc[i, top], rz["med"][top]),
                         evidence=[dict(line_id=r.line_id, ts=str(r.ts), service=r.service, level=r.level, message=r.message[:160])
                                   for r in lines.head(3).itertuples()]))
    sc.instance_anomalies = sorted(inst, key=lambda a: a["t1"])
    joblib.dump(sc, OUT / "scenarios/openstack.joblib")
    print("openstack instance alarms:", [(a["instance"][:8], a["labelled_fault"]) for a in inst])


def bgl_events():
    """Small evidence file for the dashboard: non-INFO BGL lines in the held-out test period."""
    m = json.loads((OUT / "metrics/bgl.json").read_text())
    d = pd.read_parquet(ROOT / "data/processed/bgl_events.parquet", columns=["line_id", "ts", "node", "component", "level", "message"])
    d = d[(d["ts"] >= pd.Timestamp(m["split"]["val_end"])) & (d["level"] != "INFO")]
    d.to_parquet(OUT / "bgl_test_events.parquet")
    print("bgl evidence lines:", len(d))
    bgl_explanations(m)


def _bgl_name(f, tmpl):
    import re
    suf = {"_r30m": " (last 30 min)", "_r2h": " (last 2 h)", "_r12h": " (last 12 h)", "_r24h": " (last 24 h)",
           "_d1h": " (change vs previous hour)"}
    tail = ""
    for k, v in suf.items():
        if f.endswith(k):
            f, tail = f[: -len(k)], v
    if f.startswith("tpl_") and f[4:].isdigit():
        return f'lines like "{tmpl.get(int(f[4:]), "?")[:60]}"' + tail
    base = {"volume": "log volume", "nodes": "distinct nodes logging", "templates": "distinct message types",
            "tpl_other": "uncommon message types", "since_fatal_min": "minutes since last FATAL line",
            "since_any_min": "minutes since last log line", "hour": "hour of day", "dow": "day of week",
            "smax": "most alert-like line (text model)", "n_hi": "alert-like lines", "n_mid": "suspicious lines",
            "nodes_hi": "nodes with alert-like lines", "since_hi_min": "minutes since last alert-like line",
            "since_mid_min": "minutes since last suspicious line", "onsets_24h": "alert bursts in the last 24 h",
            "onsets_7d": "alert bursts in the last 7 days"}
    if f in base:
        return base[f] + tail
    if f.startswith("lvl_"):
        return f"{f[4:]} lines" + tail
    if f.startswith("comp_"):
        return f"{f[5:]} component lines" + tail
    return f + tail


def bgl_explanations(m):
    """TreeSHAP contributions of the LightGBM predictor for every test window (dashboard 'Why')."""
    from logpulse.bgl import window_table
    meta = joblib.load(ROOT / "models/bgl.joblib")
    d = pd.read_parquet(ROOT / "data/processed/bgl_events.parquet")
    F, _, _ = window_table(d, top_templates=meta["top_templates"], line_scores=meta["line_scorer"].score(d))
    F = F[meta["columns"]]
    tmpl = d.drop_duplicates("template_id").set_index("template_id")["template"].to_dict()
    test = F[F.index >= pd.Timestamp(m["split"]["val_end"])]
    contrib = meta["lgbm"].booster_.predict(test.values, pred_contrib=True)[:, :-1]
    cols = meta["columns"]
    rows = []
    for i in range(len(test)):
        top = np.argsort(-contrib[i])[:5]
        rows.append(json.dumps([dict(feature=_bgl_name(cols[j], tmpl), contribution=round(float(contrib[i, j]), 3),
                                     value=round(float(test.values[i, j]), 1), baseline=0) for j in top if contrib[i, j] > 0]))
    pd.DataFrame({"ts": test.index, "explain": rows}).to_parquet(OUT / "bgl_explain.parquet")
    print("bgl explanations:", len(rows))


if __name__ == "__main__":
    synthetic()
    openstack_real()
    if (OUT / "metrics/bgl.json").exists():
        bgl_events()
