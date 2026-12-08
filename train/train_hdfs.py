"""HDFS_v1 benchmark: per-block anomaly detection (575,061 blocks, 2.93% anomalous).

Candidates: LightGBM, XGBoost (event counts + bigrams), BiLSTM+attention, DeepLog.
Two splits: stratified random 70/10/20 and chronological 70/10/20 (log order).
Thresholds are tuned on validation only. Best model by validation PR-AUC is saved.
"""
import json, sys, time
from collections import Counter
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy import sparse
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from logpulse.metrics import best_threshold, report
from logpulse.models.seq import BiLSTMAttn, DeepLog, pad, predict_batches, train_classifier

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/hdfs/preprocessed"
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
MAXLEN = 50
QUICK = "--quick" in sys.argv


def load():
    d = pd.read_csv(RAW / "Event_traces.csv", usecols=["BlockId", "Label", "Features"])
    seqs = [[int(e[1:]) for e in f.strip("[]").split(",") if e] for f in d["Features"]]
    y = (d["Label"] != "Success").astype(int).values
    return d["BlockId"].values, seqs, y


def featurize(seqs, bigrams=None):
    V = 30
    rows, cols, vals = [], [], []
    if bigrams is None:
        c = Counter()
        for s in seqs[:200000]:
            c.update(zip(s, s[1:]))
        bigrams = {bg: i for i, (bg, _) in enumerate(c.most_common(300))}
    for r, s in enumerate(seqs):
        cnt = Counter(s)
        for e, n in cnt.items():
            rows.append(r); cols.append(e); vals.append(n)
        for bg, n in Counter(zip(s, s[1:])).items():
            if bg in bigrams:
                rows.append(r); cols.append(V + bigrams[bg]); vals.append(n)
        rows.append(r); cols.append(V + len(bigrams)); vals.append(len(s))
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(seqs), V + len(bigrams) + 1), dtype=np.float32)
    return X, bigrams


def splits(y, kind):
    n = len(y); idx = np.arange(n)
    if kind == "random":
        tr, te = train_test_split(idx, test_size=.2, stratify=y, random_state=0)
        tr, va = train_test_split(tr, test_size=.125, stratify=y[tr], random_state=0)
    else:
        a, b = int(n * .7), int(n * .8)
        tr, va, te = idx[:a], idx[a:b], idx[b:]
    return tr, va, te


DRIFT = 0.2  # max |presence(train normals) - presence(val normals)| a feature may have


def drift_filter(X, y, tr, va):
    """Drop features whose presence among NORMAL blocks shifts between train and validation.
    Uses train+val only (never test). Also drops raw sequence length (truncated at log end)."""
    P = (X > 0).astype(np.float32)
    mt = np.asarray(P[tr][y[tr] == 0].mean(0)).ravel()
    mv = np.asarray(P[va][y[va] == 0].mean(0)).ravel()
    drop = set(np.where(np.abs(mt - mv) > DRIFT)[0]) | {X.shape[1] - 1}
    keep = np.array([j for j in range(X.shape[1]) if j not in drop])
    return keep, sorted(int(j) for j in drop if j < 30)


def run_split(kind, seqs, y, X, log):
    tr, va, te = splits(y, kind)
    if QUICK:
        tr = tr[: len(tr) // 10]
    res, scores = {}, {}
    keep, drop_ev = drift_filter(X, y, tr, va)
    log(f"[{kind}] drift filter dropped events {['E%d' % e for e in drop_ev]} and {X.shape[1] - len(keep) - len(drop_ev)} other features")
    X = X.tocsc()[:, keep].tocsr()
    seqs = [[e for e in s if e not in drop_ev] for s in seqs]
    res["_drift"] = dict(dropped_events=["E%d" % e for e in drop_ev], kept_features=int(len(keep)), threshold=DRIFT, keep_idx=[int(k) for k in keep])

    t = time.time()
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=.05, num_leaves=63, subsample=.8,
                           subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=0)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    pv, pt = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
    thr = best_threshold(y[va], pv)
    res["lightgbm"] = dict(val=report(y[va], pv, thr), test=report(y[te], pt, thr), secs=round(time.time() - t, 1))
    scores["lightgbm"] = (m, thr); log(f"[{kind}] lightgbm {res['lightgbm']['test']}")

    t = time.time()
    xm = xgb.XGBClassifier(n_estimators=600, learning_rate=.05, max_depth=8, subsample=.8,
                           colsample_bytree=.8, tree_method="hist", early_stopping_rounds=50,
                           eval_metric="aucpr", random_state=0, n_jobs=4)
    xm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    pv, pt = xm.predict_proba(X[va])[:, 1], xm.predict_proba(X[te])[:, 1]
    thr = best_threshold(y[va], pv)
    res["xgboost"] = dict(val=report(y[va], pv, thr), test=report(y[te], pt, thr), secs=round(time.time() - t, 1))
    scores["xgboost"] = (xm, thr); log(f"[{kind}] xgboost {res['xgboost']['test']}")

    t = time.time()
    P = pad(seqs, MAXLEN)
    # hybrid: the BiLSTM also sees the (drift-filtered) event counts of the block
    n_uni = int((keep < 30).sum())
    E = np.log1p(X[:, :n_uni].toarray()).astype(np.float32)
    model = BiLSTMAttn(vocab=30, extra=n_uni)
    # negative downsampling for the deep model only: all anomalies + 150k normal blocks
    rng = np.random.default_rng(0)
    tr_dl = np.concatenate([tr[y[tr] == 1], rng.permutation(tr[y[tr] == 0])[:150000]])
    model = train_classifier(model, P[tr_dl], y[tr_dl], P[va], y[va], epochs=2 if QUICK else 3, bs=1024,
                             extra=E[tr_dl], extra_v=E[va], log=log)
    pv, _ = predict_batches(model, P[va], E[va]); pt, _ = predict_batches(model, P[te], E[te])
    thr = best_threshold(y[va], pv)
    res["bilstm_attention"] = dict(val=report(y[va], pv, thr), test=report(y[te], pt, thr), secs=round(time.time() - t, 1))
    scores["bilstm_attention"] = (model, thr); log(f"[{kind}] bilstm {res['bilstm_attention']['test']}")

    # DeepLog: trained on NORMAL training sequences only (unsupervised), score = worst next-event surprise
    t = time.time()
    norm = tr[y[tr] == 0][:50000]
    dl = DeepLog(vocab=30); opt = torch.optim.Adam(dl.parameters(), lr=3e-3)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=0)
    for ep in range(1 if QUICK else 2):
        perm = np.random.permutation(norm)
        for i in range(0, len(perm), 512):
            x = torch.tensor(P[perm[i:i + 512]])
            lo = dl(x[:, :-1]); loss = lossf(lo.reshape(-1, 30), x[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()

    def dl_score(ix):
        out = []
        dl.eval()
        with torch.no_grad():
            for i in range(0, len(ix), 4096):
                x = torch.tensor(P[ix[i:i + 4096]])
                lp = torch.log_softmax(dl(x[:, :-1]), -1)
                nll = -lp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
                nll = nll.masked_fill(x[:, 1:] == 0, 0)
                out.append(nll.max(1).values.numpy())
        return np.concatenate(out)
    pv, pt = dl_score(va), dl_score(te)
    thr = best_threshold(y[va], pv)
    res["deeplog"] = dict(val=report(y[va], pv, thr), test=report(y[te], pt, thr), secs=round(time.time() - t, 1))
    log(f"[{kind}] deeplog {res['deeplog']['test']}")
    return res, scores


def main():
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    blocks, seqs, y = load()
    X, bigrams = featurize(seqs)
    log(f"loaded {len(y)} blocks, {y.sum()} anomalies, features {X.shape} in {time.time() - t0:.0f}s")
    out = {"dataset": "HDFS_v1", "blocks": int(len(y)), "anomalies": int(y.sum()), "splits": {}}
    for kind in ("random", "chronological"):
        res, sc = run_split(kind, seqs, y, X, log)
        sc["_keep"] = res["_drift"]
        out["splits"][kind] = res
        if kind == "chronological":  # deploy the model that wins on the honest split
            best = max((k for k in res if not k.startswith("_") and k in sc), key=lambda k: res[k]["val"]["pr_auc"])
            out["selected"] = best
            mdl, thr = sc[best]
            if best == "bilstm_attention":
                torch.save(mdl.state_dict(), ROOT / "models/hdfs_bilstm.pt")
            else:
                joblib.dump(mdl, ROOT / "models/hdfs_gbm.joblib")
            joblib.dump(dict(bigrams=bigrams, threshold=thr, kind=best, drift=sc["_keep"],
                             bilstm_threshold=sc["bilstm_attention"][1]), ROOT / "models/hdfs_meta.joblib")
            # always keep the attention model for evidence (explains which events mattered)
            torch.save(sc["bilstm_attention"][0].state_dict(), ROOT / "models/hdfs_bilstm.pt")
            joblib.dump(sc["lightgbm"][0], ROOT / "models/hdfs_lgbm.joblib")
    (ROOT / "outputs/metrics/hdfs.json").write_text(json.dumps(out, indent=2))
    log(f"done in {time.time() - t0:.0f}s; selected {out['selected']}")


if __name__ == "__main__":
    main()
