"""Fast checks: loaders, the agent chain on a small simulated day, the Advisor, and the API."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from logpulse.advisor import _answer_offline
from logpulse.correlator import CorrelatorAgent
from logpulse.detector import DetectorAgent
from logpulse.features import window_features
from logpulse.metrics import best_threshold, report
from logpulse.synth import generate
from logpulse.templating import template_of

RAW = ROOT / "data/raw"


@pytest.fixture(scope="module")
def day():
    ev, inc = generate(days=1, n_incidents=4, seed=5)
    det = DetectorAgent().run(window_features(ev))
    return ev, inc, det


def test_templating_masks_variables():
    assert template_of("Took 41.81 seconds to spawn") == "Took <*> seconds to spawn"
    assert "<IP>" in template_of("connect to 10.11.10.1:8774 failed")


def test_detector_flags_every_incident_before_outage(day):
    ev, inc, det = day
    a = det["is_anomaly"].unstack("service").any(axis=1)
    for r in inc.itertuples():
        w = a[r.precursor_start_ts:r.outage_start_ts]
        assert w.any(), f"incident {r.id} not detected before outage"


def test_correlator_ranks_true_root_in_top3(day):
    ev, inc, det = day
    c = CorrelatorAgent()
    for r in inc.itertuples():
        res = c.run(det, r.outage_start_ts - pd.Timedelta(minutes=5))
        assert r.root in [x["service"] for x in res["ranking"][:3]]


def test_threshold_and_report():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .4, .35, .8])
    thr = best_threshold(y, p)
    r = report(y, p, thr)
    assert r["recall"] == 1.0 and 0 <= r["precision"] <= 1


def test_advisor_offline_cites_evidence():
    snap = {"scenario": "t", "t": "x", "services": [{"service": "nova-compute", "is_anomaly": True, "symptom": "errors", "error_rate_x": 4.0,
            "lat_p95_x": 1.0, "top_metric": "error_rate", "anomaly_score": .9}],
            "correlation": {"root_cause": "nova-compute", "confidence": .9, "ranking": [], "edges": []},
            "prediction": {"risk": .8, "risk_level": "HIGH", "time_to_failure_min": 12, "counterfactuals": [], "top_features": []},
            "evidence": [{"line_id": 1234, "service": "nova-compute", "level": "ERROR", "message": "Timeout"}],
            "recommendation": {"actions": ["Restart nova-compute"], "confidence": .7, "expected_recovery_min": 15}, "instance_anomalies": []}
    out = _answer_offline("why is it failing?", snap)
    assert 1234 in out["citations"] and "nova-compute" in out["answer"]


@pytest.mark.skipif(not (RAW / "OpenStack_2k.log_structured.csv").exists(), reason="sample data not downloaded")
def test_loaders_on_loghub_samples():
    from logpulse.loaders import load_bgl, load_hdfs, load_openstack
    o = load_openstack(RAW / "OpenStack_2k.log_structured.csv")
    assert len(o) == 2000 and o["latency"].notna().any() and set(o["service"]) >= {"nova-api", "nova-compute"}
    assert len(load_hdfs(RAW / "HDFS_2k.log_structured.csv")) == 2000
    b = load_bgl(RAW / "BGL_2k.log_structured.csv")
    assert b["alert"].sum() > 0


@pytest.mark.skipif(not (ROOT / "outputs/scenarios/cascade.joblib").exists(), reason="run train/build_demo.py first")
def test_api_endpoints():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    sc = c.get("/api/scenarios").json()
    assert any(s["id"] == "cascade" for s in sc)
    bm = next(s for s in sc if s["id"] == "cascade")["bookmarks"][0]["t"]
    snap = c.get("/api/snapshot/cascade", params={"t": bm}).json()
    assert snap["prediction"]["risk"] >= 0 and "services" in snap
    a = c.post("/api/advisor", json={"question": "What should I do?", "scenario": "cascade", "t": bm}).json()
    assert a["answer"]
    assert "synthetic" in c.get("/api/metrics").json()


def test_agent_graph_runs_agents_in_order(day):
    from logpulse.pipeline import Scenario
    ev, inc, _ = day
    sc = Scenario("t", "t", ev, inc)
    r = inc.iloc[0]
    busy = sc.snapshot(r.outage_start_ts - pd.Timedelta(minutes=5))
    assert busy["agent_trace"][:2] == ["detector", "correlator"] and busy["agent_trace"][-1] == "recommender"
    assert busy["root_cause"] == r.root
    quiet = sc.snapshot(sc.times()[150])
    if not quiet["active_anomalies"]:
        assert "correlator" not in quiet["agent_trace"]
    ans, snap = sc.ask("What should I do?", r.outage_start_ts - pd.Timedelta(minutes=5))
    assert r.root in ans["answer"] and "recovery" in ans["answer"]


def test_advisor_routes_question_intent():
    from logpulse.advisor import intent_of
    assert intent_of("What should I do?") == "action"
    assert intent_of("Which service is the root cause?") == "root"
    assert intent_of("Is anything abnormal right now?") == "status"
    assert intent_of("What is the risk of an outage?") == "risk"
    assert intent_of("Why is it failing?") == "why"


def test_enrichment_patterns_and_impact():
    from logpulse.enrich import context_for, dependents_of, impact, risk_patterns
    assert context_for("nova-api")["depends_on"] and context_for("unknown") is None
    assert "nova-api" in dependents_of("nova-conductor") and dependents_of("nova-api") == []
    pats = risk_patterns([{"feature": "nova-compute__z_lat_p95__slope10", "contribution": 1.2},
                          {"feature": "nova-api__error_rate", "contribution": 0.4},
                          {"feature": "volume", "contribution": 0.01}])
    assert pats == ["increasing latency", "error spike"]
    assert "nova-api" in impact("nova-compute", ["nova-api"], 20)["degraded_dependents"]
