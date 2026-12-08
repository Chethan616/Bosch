"""Full BGL parsing (4.7M lines) and 5-minute window features for failure prediction."""
from pathlib import Path
import numpy as np
import pandas as pd
from .templating import template_of

HI, MID = 0.2, 0.02  # line-score levels: "alert-like" and "suspicious" (fixed, not tuned on test)


class LineScorer:
    """Alert-likeness of a single log line from its words (level, component, masked message).
    Words generalise to message types that first appear after training, which template ids do not.
    Fitted on the training period only; the per-line label is the training target, never an input."""

    def __init__(self, C=10.0):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.hv = HashingVectorizer(n_features=2 ** 18, ngram_range=(1, 2), token_pattern=r"[A-Za-z_]{2,}",
                                    alternate_sign=False, norm="l2")
        self.C, self.clf = C, None

    @staticmethod
    def docs(d):
        return d["level"] + " " + d["component"] + " " + d["template"].str.replace(r"<[A-Z*]+>", " ", regex=True)

    def fit(self, d):
        from scipy.sparse import vstack
        from sklearn.linear_model import LogisticRegression
        u = d.assign(doc=self.docs(d)).groupby("doc")["alert"].agg(["sum", "count"])
        X = self.hv.transform(u.index)
        w = np.r_[u["sum"].values, (u["count"] - u["sum"]).values].astype(float)
        y = np.r_[np.ones(len(u)), np.zeros(len(u))]
        m = w > 0
        self.clf = LogisticRegression(C=self.C, max_iter=3000).fit(vstack([X, X])[m], y[m], sample_weight=np.log1p(w[m]))
        return self

    def score(self, d):
        doc = self.docs(d)
        u = doc.unique()
        return doc.map(pd.Series(self.clf.predict_proba(self.hv.transform(u))[:, 1], index=u)).values.astype(np.float32)


def score_features(d, s, idx, freq="5min"):
    """Window features from line scores: the strongest line now, how many alert-like lines and
    nodes, their recent history, and how long since the last alert-like line."""
    w = d["ts"].dt.floor(freq)
    hi, mid = s > HI, s > MID
    G = pd.DataFrame(index=idx)
    G["smax"] = pd.Series(s).groupby(w.values).max().reindex(idx, fill_value=0)
    G["n_hi"] = w[hi].value_counts().reindex(idx, fill_value=0)
    G["n_mid"] = w[mid].value_counts().reindex(idx, fill_value=0)
    G["nodes_hi"] = d.loc[hi, "node"].groupby(w[hi]).nunique().reindex(idx, fill_value=0)
    roll = {}
    for c in ["smax", "n_hi", "n_mid", "nodes_hi"]:
        for k, n in [("r30m", 6), ("r2h", 24), ("r12h", 144), ("r24h", 288)]:
            r = G[c].rolling(n, min_periods=1)
            roll[f"{c}_{k}"] = r.max() if c == "smax" else r.sum()
    G = pd.concat([G, pd.DataFrame(roll)], axis=1)
    G["since_hi_min"] = _minutes_since(G["n_hi"] > 0, 5)
    G["since_mid_min"] = _minutes_since(G["n_mid"] > 0, 5)
    on = ((G["n_hi"] > 0) & (G["n_hi"].shift(1).rolling(12, min_periods=1).sum() == 0)).astype(float)
    G["onsets_24h"] = on.rolling(288, min_periods=1).sum()
    G["onsets_7d"] = on.rolling(2016, min_periods=1).sum()
    G["dow"] = idx.dayofweek
    return G.astype(np.float32)

LEVELS = ["INFO", "WARNING", "SEVERE", "ERROR", "FATAL", "FAILURE"]


def parse_bgl(path, cache=None):
    if cache and Path(cache).exists():
        return pd.read_parquet(cache)
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            p = line.rstrip("\n").split(" ", 9)
            if len(p) < 10:
                p += [""] * (10 - len(p))
            rows.append((i, p[0], p[1], p[3], p[7], p[8], p[9]))
    d = pd.DataFrame(rows, columns=["line_id", "label", "ts", "node", "component", "level", "message"])
    d["ts"] = pd.to_datetime(pd.to_numeric(d["ts"], errors="coerce"), unit="s")
    d = d.dropna(subset=["ts"])
    d["alert"] = d["label"] != "-"
    uniq = pd.Series(d["message"].unique())
    tmap = dict(zip(uniq, uniq.map(template_of)))
    d["template"] = d["message"].map(tmap)
    codes, ut = pd.factorize(d["template"])
    d["template_id"] = codes
    d = d.sort_values("ts", kind="stable").reset_index(drop=True)
    if cache:
        d.to_parquet(cache)
    return d


def window_table(d, freq="5min", top_templates=None, n_top=60, train_end=None, line_scores=None):
    """Per-window features (inputs never include the alert label). With line_scores (from a
    LineScorer fitted on the training period) the line-score features are appended."""
    w = d["ts"].dt.floor(freq)
    if top_templates is None:
        src = d if train_end is None else d[d["ts"] < train_end]
        top_templates = src["template_id"].value_counts().head(n_top).index.tolist()
    idx = pd.date_range(w.min(), w.max(), freq=freq)
    F = pd.DataFrame(index=idx)
    F["volume"] = w.value_counts().reindex(idx, fill_value=0)
    lv = pd.crosstab(w, d["level"]).reindex(index=idx, fill_value=0)
    for l in LEVELS:
        F[f"lvl_{l}"] = lv[l] if l in lv else 0
    comp = pd.crosstab(w, d["component"]).reindex(index=idx, fill_value=0)
    for c in ["KERNEL", "APP", "MMCS", "DISCOVERY", "MONITOR", "HARDWARE", "LINKCARD", "BGLMASTER", "SERV_NET", "CMCS"]:
        F[f"comp_{c}"] = comp[c] if c in comp else 0
    tt = d["template_id"].where(d["template_id"].isin(top_templates), -1)
    tc = pd.crosstab(w, tt).reindex(index=idx, fill_value=0)
    for t in top_templates:
        F[f"tpl_{t}"] = tc[t] if t in tc else 0
    F["tpl_other"] = tc[-1] if -1 in tc else 0
    F["nodes"] = d.groupby(w)["node"].nunique().reindex(idx, fill_value=0)
    F["templates"] = d.groupby(w)["template_id"].nunique().reindex(idx, fill_value=0)
    # trend features: rolling sums and change vs the previous hour
    base = ["volume", "lvl_FATAL", "lvl_ERROR", "lvl_SEVERE", "lvl_WARNING", "lvl_FAILURE", "nodes", "templates", "tpl_other"]
    for c in base:
        F[f"{c}_r30m"] = F[c].rolling(6, min_periods=1).sum()
        F[f"{c}_r2h"] = F[c].rolling(24, min_periods=1).sum()
        F[f"{c}_r12h"] = F[c].rolling(144, min_periods=1).sum()
        F[f"{c}_d1h"] = F[c].rolling(12, min_periods=1).sum() - F[c].shift(12).rolling(12, min_periods=1).sum().fillna(0)
    for t in top_templates[:30]:  # precursor memory for the most common templates
        F[f"tpl_{t}_r2h"] = F[f"tpl_{t}"].rolling(24, min_periods=1).sum()
        F[f"tpl_{t}_r12h"] = F[f"tpl_{t}"].rolling(144, min_periods=1).sum()
    F["since_fatal_min"] = _minutes_since(F["lvl_FATAL"] > 0, 5)
    F["since_any_min"] = _minutes_since(F["volume"] > 0, 5)
    F["hour"] = F.index.hour
    F = F.copy()
    if line_scores is not None:
        F = pd.concat([F, score_features(d, line_scores, idx, freq)], axis=1)
    alerts = d.loc[d["alert"], "ts"].dt.floor(freq).value_counts().reindex(idx, fill_value=0)
    return F.astype(np.float32), alerts, top_templates


def _minutes_since(mask, step):
    out, last = np.zeros(len(mask), dtype=np.float32), None
    for i, m in enumerate(mask.values):
        if m:
            last = i
        out[i] = 1e4 if last is None else (i - last) * step
    return pd.Series(np.minimum(out, 1e4), index=mask.index)


def make_targets(alerts, horizon_win=6, quiet_win=12, cap_min=720, step=5):
    """y: alert within the next H windows. calm: no alert in the current or previous `quiet_win`
    windows (used to evaluate true early warning). ttf: minutes to next alert (capped)."""
    a = (alerts.values > 0).astype(np.int8)
    n = len(a)
    fut = np.zeros(n, dtype=np.int8)
    for k in range(1, horizon_win + 1):
        fut[:-k] |= a[k:]
    past = pd.Series(a).rolling(quiet_win + 1, min_periods=1).max().values.astype(bool)
    nxt = np.full(n, np.inf); last = np.inf
    for i in range(n - 1, -1, -1):
        nxt[i] = last
        if a[i]:
            last = i
    ttf = np.minimum((nxt - np.arange(n)) * step, cap_min)
    return fut, ~past, ttf
