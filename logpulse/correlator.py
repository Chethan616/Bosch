"""Correlator Agent: lagged cross-correlation graph across services -> ranked root cause."""
import networkx as nx
import numpy as np
import pandas as pd

MAX_LAG, LOOKBACK, MIN_CORR = 8, 45, 0.5


class CorrelatorAgent:
    def __init__(self, signals=("z_error_rate", "z_lat_p95")):  # chosen on validation incidents
        self.signals = list(signals)

    def run(self, det: pd.DataFrame, t) -> dict:
        t = pd.Timestamp(t)
        z = det[self.signals].clip(lower=0).max(axis=1).unstack("service").loc[t - pd.Timedelta(minutes=LOOKBACK):t]
        z = z.clip(lower=0).rolling(3, min_periods=1).mean()
        svcs = list(z.columns)
        G = nx.DiGraph(); G.add_nodes_from(svcs)
        # a service is active if it is currently elevated; its onset is the start of the LAST
        # sustained elevated run (gaps <=2 min tolerated), so old decoy blips are ignored
        first, active = {}, []
        for sv in svcs:
            m = (z[sv] >= 1.5).values
            if not m[-5:].any():
                first[sv] = pd.NaT; continue
            i = len(m) - 1
            while not m[i]: i -= 1
            gap = 0
            while i > 0 and gap <= 2:
                i -= 1
                gap = 0 if m[i] else gap + 1
            start = i + gap if gap > 2 else i
            while start < len(m) - 1 and not m[start]: start += 1
            first[sv] = z.index[start]; active.append(sv)
        for a in active:
            for b in active:
                if a == b: continue
                best = (0, 0.0)
                for lag in range(1, MAX_LAG + 1):
                    x, y = z[a].values[:-lag], z[b].values[lag:]
                    if x.std() < 1e-6 or y.std() < 1e-6: continue
                    c = float(np.corrcoef(x, y)[0, 1])
                    if c > best[1]: best = (lag, c)
                if best[1] >= MIN_CORR:
                    G.add_edge(a, b, lag=best[0], corr=round(best[1], 2))
        t_min = min([v for v in first.values() if pd.notna(v)], default=None)
        rank = []
        for s in active:
            lead_min = (first[s] - t_min).total_seconds() / 60 if t_min is not None else 0
            out_w = sum(d["corr"] for _, _, d in G.out_edges(s, data=True))
            in_w = sum(d["corr"] for _, _, d in G.in_edges(s, data=True))
            score = 0.3 * (out_w - in_w) - 0.6 * lead_min + 0.05 * float(z[s].max())
            rank.append(dict(service=s, score=round(score, 3), first_spike=str(first[s]), peak_z=round(float(z[s].max()), 1)))
        rank.sort(key=lambda r: -r["score"])
        conf = 0.0
        if rank:
            gap = rank[0]["score"] - (rank[1]["score"] if len(rank) > 1 else 0)
            conf = float(np.clip(0.4 + gap / 3, 0.3, 0.95)) if len(rank) > 1 else 0.6
        return dict(root_cause=rank[0]["service"] if rank else None, confidence=round(conf, 2), ranking=rank,
                    edges=[dict(src=u, dst=v, **d) for u, v, d in G.edges(data=True)], services=svcs)
