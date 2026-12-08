"""Detector Agent: rolling robust baselines + Isolation Forest -> anomaly scores with evidence."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# (feature, absolute scale floor so tiny MADs don't explode)
METRICS = {"error_rate": 0.03, "lat_p95": None, "n_5xx": 1.0, "rare_templates": 1.0}
BASE_WIN, MIN_P = 120, 20


def _robust_z(s: pd.Series, floor):
    """z-score vs a rolling median/MAD of the PREVIOUS windows (no look-ahead)."""
    past = s.shift(1)
    med = past.rolling(BASE_WIN, min_periods=MIN_P).median()
    mad = (past - med).abs().rolling(BASE_WIN, min_periods=MIN_P).median() * 1.4826
    fl = floor if floor is not None else 0.2 * med.abs() + 1e-3
    return (s - med) / np.maximum(mad, fl), med


class DetectorAgent:
    """Statistical detector (threshold/robust-z) + unsupervised ML detector (Isolation Forest)."""

    def __init__(self, z_thr=5.0, confirm=(3, 4)):  # chosen on validation incidents
        self.z_thr, self.confirm = z_thr, confirm

    def run(self, feats: pd.DataFrame) -> pd.DataFrame:
        out = []
        for svc, f in feats.groupby(level="service"):
            f = f.droplevel("service")
            z = pd.DataFrame({m: _robust_z(f[m], fl)[0] for m, fl in METRICS.items()}).fillna(0)
            base = pd.DataFrame({f"{m}_base": _robust_z(f[m], fl)[1] for m, fl in METRICS.items()})
            zmax = z.clip(lower=0).max(axis=1)
            hit = (zmax >= self.z_thr).astype(int)
            k, n = self.confirm
            confirmed = hit.rolling(n, min_periods=1).sum() >= k          # k of last n windows
            X = f[["error_rate", "lat_p95", "n_5xx", "rare_templates", "volume"]].values
            iso = IsolationForest(n_estimators=150, contamination="auto", random_state=0).fit(X)
            iso_score = -iso.score_samples(X)                              # higher = stranger
            iso_n = (iso_score - np.median(iso_score)) / (np.ptp(iso_score) + 1e-9)
            r = pd.concat([f, z.add_prefix("z_"), base], axis=1)
            r["z_max"] = zmax
            r["top_metric"] = z.clip(lower=0).idxmax(axis=1)
            r["iso"] = iso_n
            r["anomaly_score"] = np.clip((zmax - 3.0) / 9.0, 0, 1)  # 0 inside normal noise, 1 at z>=12
            r["is_anomaly"] = confirmed
            r["service"] = svc
            out.append(r.reset_index().rename(columns={"index": "win"}))
        res = pd.concat(out).set_index(["win", "service"]).sort_index()
        return res


def evidence_lines(ev: pd.DataFrame, t, service, minutes=3, n=3):
    """Top log lines supporting an anomaly: errors first, then slowest, in the window before t."""
    w = ev[(ev["service"] == service) & (ev["ts"] > t - pd.Timedelta(minutes=minutes)) & (ev["ts"] <= t + pd.Timedelta(minutes=1))]
    if w.empty:
        return []
    w = w.assign(sev=w["level"].map({"ERROR": 2, "WARN": 1}).fillna(0))
    w = w.sort_values(["sev", "latency"], ascending=False, na_position="last").head(n)
    return [dict(line_id=int(r.line_id), ts=str(r.ts), service=r.service, level=r.level, message=str(r.message)[:160])
            for r in w.itertuples()]
