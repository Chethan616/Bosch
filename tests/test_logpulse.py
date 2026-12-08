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
