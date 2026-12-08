"""Full BGL parsing (4.7M lines) and 5-minute window features for failure prediction."""
from pathlib import Path
import numpy as np
import pandas as pd
from .templating import template_of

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


def window_table(d, freq="5min", top_templates=None, n_top=60, train_end=None):
    """Per-window features (inputs never include the alert label)."""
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
