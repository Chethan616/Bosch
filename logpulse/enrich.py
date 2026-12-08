"""Context enrichment, risk patterns, impact and the incident event timeline (Day 2: correlate,
enrich, predict, recommend). Pure functions over the agents' outputs and catalog.json."""
import json
from pathlib import Path

import pandas as pd

CATALOG = {k: v for k, v in json.loads((Path(__file__).parent / "catalog.json").read_text()).items() if not k.startswith("_")}


def context_for(service):
    c = CATALOG.get(service)
    return dict(c) if c else None


def dependents_of(service):
    """Services that call `service`, directly or through others (who is hit if it fails)."""
    out, todo = [], [service]
    while todo:
        s = todo.pop()
        for name, c in CATALOG.items():
            if s in c.get("depends_on", []) and name not in out and name != service:
                out.append(name)
                todo.append(name)
    return sorted(out)


# feature fragment -> risk pattern, checked in order
PATTERNS = [
    (("lat_p95", "z_lat", "latency"), "increasing latency"),
    (("error_rate", "z_error", "n_5xx", "fatal", "error", "alert-like", "suspicious"), "error spike"),
    (("volume", "log volume", "lines logging"), "load or volume spike"),
    (("rare_templates", "uncommon message", "message types"), "new or rare log messages"),
    (("n_services_anom", "max_z", "nodes with"), "problem spreading across services"),
    (("since", "bursts"), "recent failures repeating"),
]


def risk_patterns(top_features, min_contribution=0.05, n=3):
    """Name the risk patterns behind a prediction from its top SHAP features."""
    out = []
    for f in top_features:
        if f["contribution"] < min_contribution:
            continue
        name = f["feature"].lower()
        for keys, label in PATTERNS:
            if any(k in name for k in keys):
                if label not in out:
                    out.append(label)
                break
    return out[:n]


def impact(root, anomalous_now, recovery_min):
    deps = dependents_of(root)
    hit = [s for s in deps if s in anomalous_now]
    other = [s for s in anomalous_now if s != root and s not in deps]
    text = f"{len(deps)} service(s) depend on {root}: {', '.join(deps)}" if deps else f"no known service depends on {root}"
    if hit:
        text += f"; already degraded: {', '.join(hit)}"
    if other:
        text += f"; also degraded now: {', '.join(other)}"
    return dict(dependents=deps, degraded_dependents=hit, other_degraded=other, expected_recovery_min=recovery_min, summary=text)


def event_timeline(sc, t, correlation, lookback_min=45):
    """Ordered incident events for the last `lookback_min` minutes: first error line per service,
    detector alarms, risk crossing HIGH, and the root cause the Correlator chose."""
    t = pd.Timestamp(t)
    lo = t - pd.Timedelta(minutes=lookback_min)
    events = []
    services = [r["service"] for r in correlation.get("ranking", [])]
    ev = sc.events[(sc.events["ts"] > lo) & (sc.events["ts"] <= t + pd.Timedelta(minutes=1))]
    for rk in correlation.get("ranking", []):  # first error line inside each service's sustained rise
        if not rk.get("first_spike") or rk["first_spike"] == "NaT":
            continue
        start = pd.Timestamp(rk["first_spike"]) - pd.Timedelta(minutes=1)
        e = ev[(ev["service"] == rk["service"]) & (ev["level"] == "ERROR") & (ev["ts"] >= start)].head(1)
        if len(e):
            r = e.iloc[0]
            events.append(dict(ts=str(r.ts)[:19], service=rk["service"], kind="first error",
                               detail=f'line {int(r.line_id)}: "{str(r.message)[:80]}"'))
    for r in correlation.get("ranking", []):
        if r.get("first_spike") and r["first_spike"] != "NaT":
            events.append(dict(ts=r["first_spike"], service=r["service"], kind="sustained rise starts",
                               detail=f"peak z {r['peak_z']}"))
    flag = sc.det["is_anomaly"].unstack("service").loc[lo:t]
    for s in services:
        if s in flag and flag[s].any():
            events.append(dict(ts=str(flag[s].idxmax()), service=s, kind="detector alarm", detail="z >= 5 in 3 of 4 minutes"))
    if sc.risk is not None:
        r = sc.risk.loc[lo:t]
        hi = r[r >= 0.6]
        if len(hi):
            events.append(dict(ts=str(hi.index[0]), service="all", kind="risk HIGH", detail=f"predicted risk {hi.iloc[0]:.2f}"))
    if correlation.get("root_cause"):
        events.append(dict(ts=str(t), service=correlation["root_cause"], kind="root cause identified",
                           detail=f"confidence {correlation['confidence']:.2f}"))
    events.sort(key=lambda e: e["ts"])
    return events
