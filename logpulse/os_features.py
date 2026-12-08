"""Per-instance features for OpenStack VM lifecycles (timings + event counts)."""
import numpy as np
import pandas as pd

TIMINGS = {"spawn_s": r"Took ([\d.]+) seconds to spawn", "build_s": r"Took ([\d.]+) seconds to build",
           "destroy_s": r"Took ([\d.]+) seconds to destroy", "dealloc_s": r"Took ([\d.]+) seconds to deallocate"}


def instance_features(d, top_templates=None, n_top=40):
    i = d.dropna(subset=["instance"]).sort_values("ts")
    g = i.groupby("instance")
    F = pd.DataFrame({k: i["message"].str.extract(p)[0].astype(float).groupby(i["instance"]).max()
                      for k, p in TIMINGS.items()})
    F["lifetime_s"] = g["ts"].agg(lambda s: (s.max() - s.min()).total_seconds())
    F["max_gap_s"] = g["ts"].agg(lambda s: s.diff().dt.total_seconds().max() if len(s) > 1 else 0)
    F["lines"] = g.size()
    F["warn"] = g["level"].agg(lambda s: (s != "INFO").sum())
    if top_templates is None:
        top_templates = i["template_id"].value_counts().head(n_top).index.tolist()
    tc = pd.crosstab(i["instance"], i["template_id"].where(i["template_id"].isin(top_templates), "other"))
    for t in top_templates + ["other"]:
        F[f"tpl_{t}"] = tc[t] if t in tc else 0
    F = F.fillna(0)
    meta = pd.DataFrame({"part": g["part"].first(), "bad": g["bad_instance"].first(),
                         "t0": g["ts"].min(), "t1": g["ts"].max()})
    return F.astype(float), meta, top_templates
