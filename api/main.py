"""LogPulse API: serves the agents' outputs to the dashboard."""
import json, sys
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from logpulse import advisor
from logpulse.enrich import context_for, impact, risk_patterns  # noqa: E402
from logpulse.pipeline import runbook_for  # noqa: E402
from logpulse.predictor import risk_level  # noqa: E402

app = FastAPI(title="LogPulse API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
OUT = ROOT / "outputs"


@lru_cache(maxsize=None)
def scenario(name):
    p = OUT / "scenarios" / f"{name}.joblib"
    if not p.exists():
        raise HTTPException(404, f"unknown scenario {name}")
    return joblib.load(p)


@lru_cache(maxsize=None)
def bgl():
    p, m = OUT / "bgl_test_timeline.parquet", ROOT / "models/bgl.joblib"
    if not p.exists():
        return None
    tl = pd.read_parquet(p)
    meta = joblib.load(m)
    return tl, meta


@lru_cache(maxsize=None)
def bgl_explain():
    p = OUT / "bgl_explain.parquet"
    return pd.read_parquet(p).set_index("ts")["explain"] if p.exists() else None


@lru_cache(maxsize=None)
def bgl_events():
    return pd.read_parquet(OUT / "bgl_test_events.parquet")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


@app.get("/api/health")
def health():
    return {"ok": True, "llm": advisor.llm_available(), "model": advisor.MODEL}


@app.get("/api/scenarios")
def scenarios():
    out = []
    for n in ("cascade", "openstack"):
        if (OUT / "scenarios" / f"{n}.joblib").exists():
            s = scenario(n)
            idx = s.times()
            marks = []
            if s.incidents is not None:
                for r in s.incidents.itertuples():
                    marks.append(dict(label=f"Incident {r.id + 1}: 10 min before outage", t=str(r.outage_start_ts - pd.Timedelta(minutes=10))))
            for a in s.instance_anomalies:
                marks.append(dict(label=f"Slow VM {a['instance'][:8]}", t=a["t1"]))
            out.append(dict(id=n, title=s.title, description=s.description, start=str(idx[0]), end=str(idx[-1]),
                            has_prediction=s.predictor is not None, bookmarks=marks))
    if bgl():
        tl, _ = bgl()
        out.append(dict(id="bgl", title="BGL supercomputer (real, held-out period)", description="BlueGene/L RAS log, 5-minute windows, last 20% of 214 days.",
                        start=str(tl.ts.iloc[0]), end=str(tl.ts.iloc[-1]), has_prediction=True, bookmarks=[]))
    return out


@app.get("/api/timeline/{name}")
def timeline(name: str):
    if name == "bgl":
        tl, meta = bgl()
        return clean(dict(t=tl.ts.astype(str).tolist(), risk=tl.risk.round(3).tolist(), alerts=tl.alerts.astype(int).tolist(),
                          volume=tl.volume.astype(int).tolist(), threshold=meta.get("calibrated_threshold", 0.5),
                          **({"services": {"alert detector": tl.detect.round(3).tolist()}} if "detect" in tl else {})))
    return clean(scenario(name).timeline())


@app.get("/api/snapshot/{name}")
def snapshot(name: str, t: str | None = None):
    if name == "bgl":
        return clean(bgl_snapshot(t))
    return clean(scenario(name).snapshot(t))


def bgl_snapshot(t):
    tl, meta = bgl()
    ts = pd.Timestamp(t) if t else tl.ts.iloc[-1]
    i = int(min(max(tl.ts.searchsorted(ts, side="right") - 1, 0), len(tl) - 1))
    r = tl.iloc[i]
    p = float(r.risk)
    thr = meta.get("calibrated_threshold", 0.5)
    level = "HIGH" if p >= thr else "MEDIUM" if p >= thr / 2 else "LOW"
    allev = bgl_events()
    bad = allev[(allev.ts >= r.ts - pd.Timedelta(minutes=30)) & (allev.ts <= r.ts + pd.Timedelta(minutes=5))]
    bad = bad[bad.level.isin(["FATAL", "FAILURE", "SEVERE", "ERROR"])]
    comp = bad.component.value_counts()
    root = comp.index[0] if len(comp) else None
    evidence = [dict(line_id=int(x.line_id), ts=str(x.ts), service=f"{x.component} {x.node}", level=x.level, message=x.message[:160])
                for x in bad.tail(6).itertuples()]
    rec = None
    if root and level != "LOW":
        rb = runbook_for(root, "errors")
        rec = dict(service=root, symptom="errors", actions=rb["actions"], expected_recovery_min=rb["recovery_min"], confidence=round(p, 2))
    ranking = [dict(service=c, score=float(n), first_spike=str(bad[bad.component == c].ts.min()), peak_z=0.0)
               for c, n in comp.head(4).items()]
    ex = bgl_explain()
    feats = json.loads(ex.get(r.ts, "[]")) if ex is not None else []
    services = [dict(service=c, anomaly_score=round(min(n / 50, 1), 3), is_anomaly=n >= 5, z_max=None, top_metric="fatal/error lines",
                     symptom="errors", error_rate=None, lat_p95=None, error_rate_x=None, lat_p95_x=None, volume=int(n),
                     context=context_for(c))
                for c, n in comp.head(6).items()]
    if rec:
        rec["impact"] = impact(root, [x["service"] for x in services if x["is_anomaly"]], rec["expected_recovery_min"])
    events = []
    for c in comp.head(4).index:   # first error line per component in the last 30 min
        x = bad[bad.component == c].iloc[0]
        events.append(dict(ts=str(x.ts)[:19], service=c, kind="first error", detail=f'line {int(x.line_id)}: "{x.message[:80]}"'))
    win = tl[(tl.ts > r.ts - pd.Timedelta(minutes=60)) & (tl.ts <= r.ts)]
    hi = win[win.risk >= thr]
    if len(hi):
        events.append(dict(ts=str(hi.ts.iloc[0]), service="all", kind="risk above alarm threshold", detail=f"predicted risk {hi.risk.iloc[0]:.2f} (threshold {thr:.2f})"))
    if "detect" in tl:
        al = win[win.detect >= win.detect_thr]
        if len(al):
            events.append(dict(ts=str(al.ts.iloc[0]), service="all", kind="alert detected", detail="text model flags an alert line"))
    if root:
        events.append(dict(ts=str(r.ts), service=root, kind="root cause identified", detail=f"most fatal/error lines ({int(comp.iloc[0])})"))
    events.sort(key=lambda e: e["ts"])
    anomaly = float(r.detect) if "detect" in tl else min(len(bad) / 100, 1)  # detector: alert in this window
    return dict(scenario="bgl", t=str(r.ts), anomaly_score=round(anomaly, 3), alert_detected=bool("detect" in tl and r.detect >= r.detect_thr), active_anomalies=sum(s["is_anomaly"] for s in services),
                services=services, correlation=dict(root_cause=root, confidence=0.5 if root else 0, ranking=ranking, edges=[], services=[]),
                prediction=dict(risk=round(p, 3), risk_level=level, time_to_failure_min=round(float(r.ttf_pred), 0) if level != "LOW" else None,
                                horizon_min=30, top_features=feats, counterfactuals=[],
                                patterns=risk_patterns(feats) if level != "LOW" else []),
                event_timeline=events,
                evidence=evidence, recommendation=rec, root_cause=root, confidence=0.5 if root else 0,
                alerts_in_window=int(r.alerts), instance_anomalies=[])


class Ask(BaseModel):
    question: str
    scenario: str
    t: str | None = None


@app.post("/api/advisor")
def ask(q: Ask):
    if q.scenario == "bgl":
        return clean(advisor.answer(q.question, clean(bgl_snapshot(q.t))))
    ans, snap = scenario(q.scenario).ask(q.question, q.t)   # agent graph: ... -> recommend -> advise
    return clean(dict(ans, agent_trace=snap["agent_trace"] + ["advisor"]))


@app.get("/api/metrics")
def metrics():
    out = {}
    for f in (OUT / "metrics").glob("*.json"):
        out[f.stem] = json.loads(f.read_text())
    return clean(out)
