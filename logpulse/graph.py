"""LangGraph orchestration of the five agents.

The Parser and the Detector's statistics run once over the whole log when a Scenario is built
(they are batch jobs). For a point in time t, this graph runs the agents in turn and passes one
shared state between them:

    detect -> (anomalies?) -> correlate -> predict -> recommend -> (question?) -> advise -> END
                         \\-> predict (nothing abnormal: skip correlation)

Each node only adds its own keys to the state, and appends its name to `trace`, so the dashboard
can show which agents ran. If langgraph is not installed the same nodes run in the same order.
"""
from typing import Any, TypedDict

import pandas as pd

from .detector import evidence_lines
from .enrich import context_for, event_timeline, impact, risk_patterns
from .predictor import risk_level


class AgentState(TypedDict, total=False):
    scenario: Any          # the Scenario (precomputed Parser + Detector output)
    t: Any                 # timestamp being analysed
    question: str          # optional question for the Advisor
    services: list         # Detector: per-service health at t
    anomalous: list        # Detector: services flagged now
    correlation: dict      # Correlator: root cause, ranking, dependency edges
    timeline: list         # Correlator: ordered incident events (first errors, alarms, risk HIGH, root cause)
    prediction: dict       # Predictor: risk, level, time to failure, SHAP, counterfactuals
    evidence: list         # Recommender: log lines supporting the diagnosis
    recommendation: dict   # Recommender: runbook actions, confidence, recovery time
    answer: dict           # Advisor: grounded answer
    trace: list            # agents that ran, in order


def detect(state):
    sc, t = state["scenario"], state["t"]
    d = sc.det.xs(t, level="win")
    services = []
    for s, r in d.iterrows():
        symptom = "latency" if r["top_metric"] == "lat_p95" else "errors"
        services.append(dict(service=s, anomaly_score=round(float(r["anomaly_score"]), 3),
                             is_anomaly=bool(r["is_anomaly"]), z_max=round(float(r["z_max"]), 2),
                             top_metric=r["top_metric"], symptom=symptom,
                             error_rate=round(float(r["error_rate"]), 4), lat_p95=round(float(r["lat_p95"]), 3),
                             error_rate_x=round(float(r["error_rate"] / max(r["error_rate_base"], 0.01)), 1) if pd.notna(r["error_rate_base"]) else None,
                             lat_p95_x=round(float(r["lat_p95"] / max(r["lat_p95_base"], 1e-3)), 1) if pd.notna(r["lat_p95_base"]) else None,
                             volume=int(r["volume"]), context=context_for(s)))
    return dict(services=services, anomalous=[s for s in services if s["is_anomaly"]],
                trace=state.get("trace", []) + ["detector"])


def correlate(state):
    sc, t = state["scenario"], state["t"]
    corr = sc.corr.run(sc.det, t)
    return dict(correlation=corr, timeline=event_timeline(sc, t, corr), trace=state["trace"] + ["correlator"])


def predict(state):
    sc, t = state["scenario"], state["t"]
    corr = state.get("correlation") or dict(root_cause=None, confidence=0, ranking=[], edges=[],
                                            services=[s["service"] for s in state["services"]])
    if sc.predictor is None:
        return dict(correlation=corr, prediction=None, trace=state["trace"])
    i = sc.X.index.get_loc(t)
    ex = sc.predictor.explain(sc.X, i)
    p = float(sc.risk.iloc[i])
    ttf = float(sc.ttf.iloc[i]) if p >= 0.3 else None
    pred = dict(risk=round(p, 3), risk_level=risk_level(p), time_to_failure_min=round(ttf, 1) if ttf else None,
                horizon_min=15, top_features=ex["top_features"], counterfactuals=ex["counterfactuals"],
                patterns=risk_patterns(ex["top_features"]) if p >= 0.3 else [])
    return dict(correlation=corr, prediction=pred, trace=state["trace"] + ["predictor"])


def recommend(state):
    from .pipeline import runbook_for
    sc, t = state["scenario"], state["t"]
    corr, pred = state["correlation"], state.get("prediction")
    root = corr["root_cause"]
    evidence = []
    for s in ([root] if root else []) + [a["service"] for a in state["anomalous"] if a["service"] != root]:
        evidence += evidence_lines(sc.events, t, s, n=3)
    rec = None
    if root:
        sym = next(s["symptom"] for s in state["services"] if s["service"] == root)
        rb = runbook_for(root, sym)
        conf = corr["confidence"] * (0.5 + 0.5 * (pred["risk"] if pred else 0.5))
        rec = dict(service=root, symptom=sym, actions=rb["actions"], expected_recovery_min=rb["recovery_min"],
                   confidence=round(conf, 2),
                   impact=impact(root, [a["service"] for a in state["anomalous"]], rb["recovery_min"]))
    return dict(evidence=evidence[:8], recommendation=rec, trace=state["trace"] + ["recommender"])


def advise(state):
    from . import advisor
    return dict(answer=advisor.answer(state["question"], to_snapshot(state)), trace=state["trace"] + ["advisor"])


def _after_detect(state):
    return "correlate" if state["anomalous"] else "predict"


def _after_recommend(state):
    return "advise" if state.get("question") else "end"


def build_graph():
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(AgentState)
    for name, fn in [("detect", detect), ("correlate", correlate), ("predict", predict),
                     ("recommend", recommend), ("advise", advise)]:
        g.add_node(name, fn)
    g.add_edge(START, "detect")
    g.add_conditional_edges("detect", _after_detect, {"correlate": "correlate", "predict": "predict"})
    g.add_edge("correlate", "predict")
    g.add_edge("predict", "recommend")
    g.add_conditional_edges("recommend", _after_recommend, {"advise": "advise", "end": END})
    g.add_edge("advise", END)
    return g.compile()


_GRAPH = None


def run(scenario, t, question=None):
    """Run the agents for time t (and optionally a question). Returns the final state."""
    global _GRAPH
    state = dict(scenario=scenario, t=t, question=question, trace=[])
    try:
        if _GRAPH is None:
            _GRAPH = build_graph()
        return _GRAPH.invoke(state)
    except ImportError:  # langgraph missing: same nodes, same order
        state.update(detect(state))
        if _after_detect(state) == "correlate":
            state.update(correlate(state))
        state.update(predict(state))
        state.update(recommend(state))
        if _after_recommend(state) == "advise":
            state.update(advise(state))
        return state


def to_snapshot(state):
    sc, t = state["scenario"], state["t"]
    services, corr = state["services"], state["correlation"]
    return dict(scenario=sc.name, t=str(t), anomaly_score=round(max([s["anomaly_score"] for s in services] + [0]), 3),
                active_anomalies=len(state["anomalous"]), services=services, correlation=corr,
                prediction=state.get("prediction"), evidence=state["evidence"], recommendation=state["recommendation"],
                root_cause=corr["root_cause"], confidence=corr["confidence"],
                instance_anomalies=[a for a in sc.instance_anomalies
                                    if pd.Timestamp(a["t1"]) <= t + pd.Timedelta(minutes=1)][-5:],
                event_timeline=state.get("timeline", []), agent_trace=list(state["trace"]))


def mermaid():
    """Mermaid diagram of the compiled graph (for the docs)."""
    return build_graph().get_graph().draw_mermaid()
