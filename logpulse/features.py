"""Windowing + feature extraction (Parser Agent output -> window features)."""
import numpy as np
import pandas as pd

FEATS = ["volume", "n_warn", "n_error", "error_rate", "lat_mean", "lat_p95", "n_5xx",
         "new_templates", "rare_templates"]


def window_features(ev: pd.DataFrame, freq="1min", rare_frac=0.005) -> pd.DataFrame:
    """One row per (window, service). Missing windows are filled with zero-volume rows."""
    d = ev.copy()
    d["win"] = d["ts"].dt.floor(freq)
    freq_t = d["template_id"].map(d["template_id"].value_counts(normalize=True))
    d["rare"] = freq_t < rare_frac
    d["is_new"] = ~d.duplicated("template_id")
    d["err"] = d["level"].eq("ERROR")
    d["warn"] = d["level"].eq("WARN")
    d["s5xx"] = d["status"].ge(500).fillna(False)
    g = d.groupby(["win", "service"])
    f = pd.DataFrame({
        "volume": g.size(), "n_warn": g["warn"].sum(), "n_error": g["err"].sum(),
        "lat_mean": g["latency"].mean(), "lat_p95": g["latency"].quantile(.95),
        "n_5xx": g["s5xx"].sum(), "new_templates": g["is_new"].sum(), "rare_templates": g["rare"].sum()})
    f["error_rate"] = (f["n_error"] + 0.5 * f["n_warn"]) / f["volume"].clip(lower=1)
    # dense grid so every service has every window
    wins = pd.date_range(d["win"].min(), d["win"].max(), freq=freq)
    idx = pd.MultiIndex.from_product([wins, sorted(d["service"].dropna().unique())], names=["win", "service"])
    f = f.reindex(idx)
    f[["volume", "n_warn", "n_error", "n_5xx", "new_templates", "rare_templates", "error_rate"]] = \
        f[["volume", "n_warn", "n_error", "n_5xx", "new_templates", "rare_templates", "error_rate"]].fillna(0)
    f[["lat_mean", "lat_p95"]] = f.groupby(level="service")[["lat_mean", "lat_p95"]].transform(
        lambda s: s.ffill().bfill())
    return f[FEATS].astype(float)
