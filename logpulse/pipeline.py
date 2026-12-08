"""Multi-agent pipeline. Five agents share one data contract:

  Parser -> events (schema.EVENT_COLS)
  Detector -> per-(window, service) anomaly scores + z-scores
  Correlator -> root-cause ranking + lagged dependency graph
  Predictor -> risk, time-to-failure, SHAP contributions, counterfactuals
  Advisor -> grounded natural-language answers + runbook actions

A Scenario runs the Parser and Detector once over the log; snapshot(t) runs the LangGraph agent
graph (graph.py) for time t and returns the JSON contract.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .correlator import CorrelatorAgent
from .detector import DetectorAgent
from .features import window_features
from .predictor import PredictorAgent, predictor_features, targets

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
        """Run the agent graph (see graph.py) for time t and return the JSON contract."""
        from . import graph
        return graph.to_snapshot(graph.run(self, self.nearest(t)))

    def ask(self, question, t=None):
        """Run the agent graph with a question: the Advisor node answers from the same state."""
        from . import graph
        st = graph.run(self, self.nearest(t), question=question)
        return st["answer"], graph.to_snapshot(st)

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
