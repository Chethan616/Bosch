"""Multi-agent pipeline. Five agents share one data contract:

  Parser -> events (schema.EVENT_COLS)
  Detector -> per-(window, service) anomaly scores + z-scores
  Correlator -> root-cause ranking + lagged dependency graph
  Predictor -> risk, time-to-failure, SHAP contributions, counterfactuals
  Advisor -> grounded natural-language answers + runbook actions

A Scenario precomputes everything once; snapshot(t) returns the JSON contract for time t.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .correlator import CorrelatorAgent
from .detector import DetectorAgent, evidence_lines
from .features import window_features
from .predictor import PredictorAgent, predictor_features, risk_level, targets

RUNBOOK = json.loads((Path(__file__).parent / "runbook.json").read_text())


def runbook_for(service, symptom):
    entry = RUNBOOK.get(service, RUNBOOK["_default"])
    return entry.get(symptom) or entry.get("errors") or RUNBOOK["_default"]["errors"]


class Scenario:
    """Service-level scenario (OpenStack-style): all five agents."""

    def __init__(self, name, title, events, incidents=None, predictor=None, description=""):
        self.name, self.title, self.description = name, title, description
        self.events = events
        self.incidents = incidents
        self.feats = window_features(events)
        self.det = DetectorAgent().run(self.feats)
        self.corr = CorrelatorAgent()
        self.X = predictor_features(self.det)
        self.predictor = predictor
        self.risk = pd.Series(predictor.predict(self.X), index=self.X.index) if predictor else None
        self.ttf = pd.Series(predictor.ttf(self.X), index=self.X.index) if predictor else None
        self.instance_anomalies = []

    # ---- agent outputs at time t ----
    def times(self):
        return self.X.index

    def nearest(self, t):
        idx = self.X.index
        t = pd.Timestamp(t) if t is not None else idx[-1]
        return idx[min(max(idx.searchsorted(t, side="right") - 1, 0), len(idx) - 1)]

    def snapshot(self, t=None):
        t = self.nearest(t)
        d = self.det.xs(t, level="win")
        services = []
        for s, r in d.iterrows():
            symptom = "latency" if r["top_metric"] == "lat_p95" else "errors"
            services.append(dict(service=s, anomaly_score=round(float(r["anomaly_score"]), 3),
                                 is_anomaly=bool(r["is_anomaly"]), z_max=round(float(r["z_max"]), 2),
                                 top_metric=r["top_metric"], symptom=symptom,
                                 error_rate=round(float(r["error_rate"]), 4), lat_p95=round(float(r["lat_p95"]), 3),
                                 error_rate_x=round(float(r["error_rate"] / max(r["error_rate_base"], 0.01)), 1) if pd.notna(r["error_rate_base"]) else None,
                                 lat_p95_x=round(float(r["lat_p95"] / max(r["lat_p95_base"], 1e-3)), 1) if pd.notna(r["lat_p95_base"]) else None,
                                 volume=int(r["volume"])))
        anomalous = [s for s in services if s["is_anomaly"]]
        corr = self.corr.run(self.det, t) if anomalous else dict(root_cause=None, confidence=0, ranking=[], edges=[], services=list(d.index))
        pred = None
        if self.predictor is not None:
            i = self.X.index.get_loc(t)
            ex = self.predictor.explain(self.X, i)
            p = float(self.risk.iloc[i])
            ttf = float(self.ttf.iloc[i]) if p >= 0.3 else None
            pred = dict(risk=round(p, 3), risk_level=risk_level(p), time_to_failure_min=round(ttf, 1) if ttf else None,
                        horizon_min=15, top_features=ex["top_features"], counterfactuals=ex["counterfactuals"])
        root = corr["root_cause"]
        evidence = []
        for s in ([root] if root else []) + [a["service"] for a in anomalous if a["service"] != root]:
            evidence += evidence_lines(self.events, t, s, n=3)
        evidence = evidence[:8]
        rec = None
        if root:
            sym = next(s["symptom"] for s in services if s["service"] == root)
            rb = runbook_for(root, sym)
            conf = corr["confidence"] * (0.5 + 0.5 * (pred["risk"] if pred else 0.5))
            rec = dict(service=root, symptom=sym, actions=rb["actions"], expected_recovery_min=rb["recovery_min"],
                       confidence=round(conf, 2))
        overall = max([s["anomaly_score"] for s in services] + [0])
        return dict(scenario=self.name, t=str(t), anomaly_score=round(overall, 3),
                    active_anomalies=len(anomalous), services=services, correlation=corr,
                    prediction=pred, evidence=evidence, recommendation=rec,
                    root_cause=root, confidence=corr["confidence"],
                    instance_anomalies=[a for a in self.instance_anomalies
                                        if pd.Timestamp(a["t1"]) <= t + pd.Timedelta(minutes=1)][-5:])

    def timeline(self):
        a = self.det["anomaly_score"].unstack("service")
        out = dict(t=[str(x) for x in a.index], services={s: a[s].round(3).tolist() for s in a.columns},
                   n_anomalous=self.det["is_anomaly"].unstack("service").sum(axis=1).astype(int).tolist())
        if self.risk is not None:
            out["risk"] = self.risk.round(3).tolist()
        if self.incidents is not None:
            out["incidents"] = [dict(id=int(r.id), root=r.root, precursor=str(r.precursor_start_ts),
                                     start=str(r.outage_start_ts), end=str(r.outage_end_ts))
                                for r in self.incidents.itertuples()]
        return out
