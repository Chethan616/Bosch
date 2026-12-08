"""BGL failure prediction: will an alert occur in the next 30 minutes?

Input: 5-minute window features from the logs (levels, components, templates, trends).
The per-line alert label is used ONLY to build targets, never as an input.
Chronological split 60/20/20 (train / validation / test). Thresholds tuned on validation.
Candidates: LightGBM, XGBoost, logistic regression baseline, GRU over the last 2 hours.
"""
import json, sys, time
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from logpulse.bgl import parse_bgl, window_table, make_targets, LineScorer
from logpulse.metrics import best_threshold, report

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
H_WIN, STEP, SEQ = 6, 5, 24  # 30-minute horizon, 5-minute windows, GRU sees 2 hours


class GRUNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gru = nn.GRU(d, 64, batch_first=True)
        self.cls = nn.Linear(64, 1)
        self.reg = nn.Linear(64, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        z = h[:, -1]
        return self.cls(z).squeeze(-1), self.reg(z).squeeze(-1)


def seq_tensor(X, idx):
    out = np.zeros((len(idx), SEQ, X.shape[1]), dtype=np.float32)
    for j, i in enumerate(idx):
        lo = max(0, i - SEQ + 1)
        out[j, SEQ - (i - lo + 1):] = X[lo:i + 1]
    return out


def lead_times(times, alerts, prob, thr, idx):
    """Alert episodes (onset after >=1h without alerts) in the test period. Warned = an alarm was
    raised in the 30 minutes before onset; lead = minutes from the earliest of those alarms."""
    a = alerts.values > 0
    lo_t, hi_t = idx[0], idx[-1]
    leads = []
    for i in range(lo_t, hi_t + 1):
        if a[i] and not a[max(0, i - 12):i].any():
            look = range(max(lo_t, i - H_WIN), i)
            hit = [k for k in look if prob[k] >= thr]
            leads.append((i - hit[0]) * STEP if hit else 0)
    r = np.array(leads)
    return dict(episodes=int(len(r)), warned=int((r > 0).sum()),
                warned_pct=round(float((r > 0).mean()), 3) if len(r) else None,
                median_lead_min=float(np.median(r[r > 0])) if (r > 0).any() else 0.0)


def main():
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    d = parse_bgl(ROOT / "data/raw/bgl/BGL.log", ROOT / "data/processed/bgl_events.parquet")
    tmin, tmax = d["ts"].min(), d["ts"].max()
    t_tr = tmin + (tmax - tmin) * .6
    t_va = tmin + (tmax - tmin) * .8
    scorer = LineScorer().fit(d[d["ts"] < t_tr])        # words of each line -> alert-likeness (train period only)
    s = scorer.score(d)
    log(f"line scorer fitted ({time.time() - t0:.0f}s)")
    F, alerts, top = window_table(d, train_end=t_tr, line_scores=s)
    y, calm, ttf = make_targets(alerts, H_WIN)
    times = F.index
    n = len(F)
    tr = np.where(times < t_tr)[0][:-H_WIN]          # purge: targets must not cross the split
    va = np.where((times >= t_tr) & (times < t_va))[0][:-H_WIN]
    te = np.where(times >= t_va)[0][:-H_WIN]
    X = F.values
    cols = list(F.columns)
    log(f"windows {n}, features {X.shape[1]}, positives train/val/test "
        f"{y[tr].mean():.3f}/{y[va].mean():.3f}/{y[te].mean():.3f}  ({time.time() - t0:.0f}s)")

    # ---- Task A: DETECTION. Does this 5-minute window contain an alert? (inputs = this window's logs)
    yd = (alerts.values > 0).astype(int)
    trd, vad, ted = (np.where(m)[0] for m in (times < t_tr, (times >= t_tr) & (times < t_va), times >= t_va))
    det = lgb.LGBMClassifier(n_estimators=1000, learning_rate=.05, num_leaves=31, verbose=-1, random_state=0)
    det.fit(X[trd], yd[trd], eval_set=[(X[vad], yd[vad])], callbacks=[lgb.early_stopping(100, verbose=False)])
    smax = F["smax"].values
    cand = {"lightgbm": det.predict_proba(X)[:, 1], "max_line_score": smax}
    det_cands = {}
    for k, pa in cand.items():
        th = best_threshold(yd[vad], pa[vad])
        det_cands[k] = dict(val=report(yd[vad], pa[vad], th), test=report(yd[ted], pa[ted], th))
        log(f"detection {k}: val F1 {det_cands[k]['val']['f1']} test {det_cands[k]['test']}")
    det_kind = max(det_cands, key=lambda k: (det_cands[k]["val"]["f1"], det_cands[k]["val"]["pr_auc"]))
    P_det = cand[det_kind]; thr_d = det_cands[det_kind]["val"]["threshold"]
    det_res = dict(model=det_kind, val=det_cands[det_kind]["val"], test=det_cands[det_kind]["test"],
                   candidates={k: v["test"] for k, v in det_cands.items()})
    act = F["volume"].values[ted] > 0
    det_res["test_active_windows"] = report(yd[ted][act], P_det[ted][act], thr_d)
    log(f"detection selected {det_kind}: {det_res['test']}")

    res, models, P_all = {}, {}, {}

    def evaluate(name, pv, pt, secs):
        thr = best_threshold(y[va], pv)
        res[name] = dict(val=report(y[va], pv, thr), test=report(y[te], pt, thr),
                         test_calm=report(y[te][calm[te]], pt[calm[te]], thr),
                         lead=lead_times(times, alerts, np.r_[np.zeros(te[0]), pt, np.zeros(n - te[-1] - 1)], thr, te),
                         secs=round(secs, 1))
        log(f"{name}: test {res[name]['test']['f1']} F1 / {res[name]['test']['pr_auc']} PR-AUC; "
            f"calm {res[name]['test_calm']['pr_auc']} PR-AUC; lead {res[name]['lead']}")
        return thr

    t = time.time()
    lg = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=31, min_child_samples=40,
                            subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1.0,
                            verbose=-1, random_state=0)
    lg.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="average_precision",
           callbacks=[lgb.early_stopping(100, verbose=False)])
    P_all["lightgbm"] = lg.predict_proba(X)[:, 1]
    models["lightgbm"] = (lg, evaluate("lightgbm", P_all["lightgbm"][va], P_all["lightgbm"][te], time.time() - t))

    t = time.time()
    xg = xgb.XGBClassifier(n_estimators=1500, learning_rate=.03, max_depth=6, subsample=.8, colsample_bytree=.7,
                           tree_method="hist", early_stopping_rounds=100, eval_metric="aucpr", random_state=0, n_jobs=4)
    xg.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    P_all["xgboost"] = xg.predict_proba(X)[:, 1]
    models["xgboost"] = (xg, evaluate("xgboost", P_all["xgboost"][va], P_all["xgboost"][te], time.time() - t))

    t = time.time()
    sc = StandardScaler().fit(np.log1p(np.clip(X[tr], 0, None)))
    Z = sc.transform(np.log1p(np.clip(X, 0, None))).astype(np.float32)
    lr = LogisticRegression(max_iter=2000, C=.5, class_weight="balanced").fit(Z[tr], y[tr])
    P_all["logistic"] = lr.predict_proba(Z)[:, 1]
    models["logistic"] = (lr, evaluate("logistic", P_all["logistic"][va], P_all["logistic"][te], time.time() - t))

    # multi-task GRU: P(alert in 30 min) + log time-to-failure
    t = time.time()
    g = GRUNet(Z.shape[1]); opt = torch.optim.Adam(g.parameters(), lr=1e-3)
    pw = torch.tensor(float((1 - y[tr].mean()) / y[tr].mean()))
    bce, mse = nn.BCEWithLogitsLoss(pos_weight=pw), nn.SmoothL1Loss()
    Sva, Ste = torch.tensor(seq_tensor(Z, va)), torch.tensor(seq_tensor(Z, te))
    lt = torch.tensor(np.log1p(ttf), dtype=torch.float32)
    best, state = -1, None
    for ep in range(8):
        g.train()
        for b in np.array_split(np.random.permutation(tr), max(1, len(tr) // 256)):
            xb = torch.tensor(seq_tensor(Z, b))
            lo, rg = g(xb)
            loss = bce(lo, torch.tensor(y[b], dtype=torch.float32)) + .3 * mse(rg, lt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        g.eval()
        with torch.no_grad():
            pv = torch.sigmoid(g(Sva)[0]).numpy()
        ap = average_precision_score(y[va], pv)
        if ap > best:
            best, state = ap, {k: v.clone() for k, v in g.state_dict().items()}
    g.load_state_dict(state); g.eval()
    allp = []
    with torch.no_grad():
        for b in np.array_split(np.arange(n), max(1, n // 2048)):
            allp.append(torch.sigmoid(g(torch.tensor(seq_tensor(Z, b)))[0]).numpy())
    P_all["gru"] = np.concatenate(allp)
    models["gru"] = (g, evaluate("gru", P_all["gru"][va], P_all["gru"][te], time.time() - t))

    # rank-average ensemble of the four; eligible only if it wins on VALIDATION
    from scipy.stats import rankdata
    ens = np.mean([rankdata(P_all[k]) / n for k in ("lightgbm", "xgboost", "logistic", "gru")], axis=0)
    P_all["ensemble"] = ens
    models["ensemble"] = (None, evaluate("ensemble", ens[va], ens[te], 0))

    # time-to-failure regressor: trained only where an alert is within 2 hours (L1 loss),
    # judged on the same kind of windows against a constant guess
    near = lambda ix: ix[ttf[ix] <= 120]
    reg = lgb.LGBMRegressor(n_estimators=800, learning_rate=.03, num_leaves=15, min_child_samples=30,
                            objective="l1", verbose=-1, random_state=0)
    reg.fit(X[near(tr)], ttf[near(tr)], eval_set=[(X[near(va)], ttf[near(va)])], callbacks=[lgb.early_stopping(100, verbose=False)])
    m = near(te)
    pred = np.clip(reg.predict(X[m]), 0, 120)
    naive = np.full(len(m), np.median(ttf[near(tr)]))
    ttf_res = dict(mae_min=round(mean_absolute_error(ttf[m], pred), 1),
                   baseline_mae_min=round(mean_absolute_error(ttf[m], naive), 1), n=int(len(m)))
    log(f"ttf: {ttf_res}")

    best_name = max(res, key=lambda k: res[k]["val"]["pr_auc"])
    out = dict(dataset="BGL", detection=det_res, task="alert within next 30 minutes", windows=int(n), window="5min",
               split=dict(train_end=str(t_tr), val_end=str(t_va)), selected=best_name,
               models=res, time_to_failure=ttf_res,
               notes="test_calm = windows with no alert in the previous hour (true early warning).")
    (ROOT / "outputs/metrics/bgl.json").write_text(json.dumps(out, indent=2))
    mdl, thr = models[best_name]
    torch.save(models["gru"][0].state_dict(), ROOT / "models/bgl_gru.pt")
    joblib.dump(dict(model=mdl if best_name not in ("gru", "ensemble") else None, kind=best_name, threshold=thr, columns=cols,
                     top_templates=top, scaler=sc, ttf=reg, detector=det, detector_kind=det_kind, detector_threshold=thr_d, line_scorer=scorer, lgbm=lg, lgbm_threshold=thr, selected_threshold=thr),
                ROOT / "models/bgl.joblib")
    # cache a demo slice of the test period for the dashboard
    # Platt calibration on validation so the dashboard shows a probability, not a raw score
    from sklearn.linear_model import LogisticRegression as LR
    lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    cal = LR(C=10).fit(lg_(P_all[best_name][va]), y[va])
    pt_best = cal.predict_proba(lg_(P_all[best_name]))[:, 1]
    thr_cal = float(cal.predict_proba(lg_(np.array([thr])))[0, 1])
    meta = joblib.load(ROOT / "models/bgl.joblib"); meta["calibrated_threshold"] = thr_cal
    joblib.dump(meta, ROOT / "models/bgl.joblib")
    pd.DataFrame({"ts": times, "risk": pt_best, "alerts": alerts.values, "ttf_pred": np.clip(reg.predict(X), 0, 120),
                  "volume": F["volume"].values, "fatal": F["lvl_FATAL"].values, "detect": P_det, "detect_thr": thr_d}).iloc[te[0]:].to_parquet(
        ROOT / "outputs/bgl_test_timeline.parquet")
    log(f"selected {best_name}; done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
