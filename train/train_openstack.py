"""OpenStack: detect anomalous VM instances (injected performance faults).

Unsupervised: fit on normal1 (557 instances), set the alarm threshold on normal2
(1,314 normal instances, target <=0.5% false alarms), test on the abnormal run
(198 instances, 4 injected faults). Candidates: robust z-score on timings,
Isolation Forest, dense autoencoder (PyTorch).
"""
import json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from logpulse.openstack import load_full
from logpulse.os_features import instance_features, TIMINGS
from logpulse.metrics import report

torch.manual_seed(0); np.random.seed(0)
FAR = 0.005


def main():
    cache = ROOT / "data/processed/openstack_events.parquet"
    d = pd.read_parquet(cache) if cache.exists() else load_full(ROOT / "data/raw/openstack")[0]
    tr_top = d[d["part"] == "normal1"]
    _, _, top = instance_features(tr_top)
    F, meta, _ = instance_features(d, top)
    tr, va, te = (meta["part"] == p for p in ("normal1", "normal2", "abnormal"))
    y_te = meta.loc[te, "bad"].astype(int).values
    tcols = list(TIMINGS) + ["lifetime_s", "max_gap_s"]
    res, models = {}, {}

    def finish(name, s_va, s_te, extra=None):
        thr = float(np.quantile(s_va, 1 - FAR))
        r = report(y_te, s_te, thr)
        r["val_false_alarm_rate"] = round(float((s_va >= thr).mean()), 4)
        r["bad_ranks"] = sorted(int(x) for x in pd.Series(s_te).rank(ascending=False)[y_te == 1])
        res[name] = r
        print(name, {k: r[k] for k in ("precision", "recall", "f1", "pr_auc", "bad_ranks", "val_false_alarm_rate")})
        return thr

    med = F.loc[tr, tcols].median(); mad = (F.loc[tr, tcols] - med).abs().median() * 1.4826 + 1e-3
    zs = lambda X: ((X[tcols] - med) / mad).clip(lower=0).max(axis=1).values
    models["robust_z"] = dict(med=med, mad=mad, thr=finish("robust_z", zs(F[va]), zs(F[te])))

    sc = StandardScaler().fit(np.log1p(F[tr]))
    Z = lambda X: sc.transform(np.log1p(X)).astype(np.float32)
    iso = IsolationForest(n_estimators=400, random_state=0).fit(Z(F[tr]))
    models["isolation_forest"] = dict(model=iso, thr=finish("isolation_forest", -iso.score_samples(Z(F[va])), -iso.score_samples(Z(F[te]))))

    D = F.shape[1]
    ae = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, 8), nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, D))
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt = torch.tensor(Z(F[tr]))
    for ep in range(400):
        loss = ((ae(Xt) - Xt) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    ae.eval()
    err = lambda X: ((ae(torch.tensor(Z(X))) - torch.tensor(Z(X))) ** 2).mean(1).detach().numpy()
    models["autoencoder"] = dict(state=ae.state_dict(), thr=finish("autoencoder", err(F[va]), err(F[te])))

    # chosen BEFORE looking at test results: no positives exist outside the test run, so
    # picking by test F1 would be selection on test. robust_z is the most explainable.
    best = "robust_z"
    out = dict(dataset="OpenStack", task="anomalous VM instance detection", train="normal1 (557 instances)",
               threshold_set_on="normal2 (1314 normal instances), 0.5% false-alarm target",
               test="abnormal run (198 instances, 4 injected faults)", selected=best, models=res,
               caveat="Only 4 positive instances: treat these numbers as a sanity check, not a benchmark.")
    (ROOT / "outputs/metrics/openstack.json").write_text(json.dumps(out, indent=2))
    joblib.dump(dict(models=models, scaler=sc, top=top, tcols=tcols, selected=best, columns=list(F.columns)),
                ROOT / "models/openstack.joblib")
    print("selected", best)


if __name__ == "__main__":
    main()
