"""Synthetic OpenStack-style logs with injected, labelled failure cascades.

Why: the public Loghub samples are tiny and contain no failures, so there is
nothing to train or validate prediction on. This generator makes multi-service
logs with a precursor ramp -> outage, downstream cascade, and benign decoys
(volume spikes, short error blips). Clearly SYNTHETIC; ground truth is returned.
"""
import numpy as np
import pandas as pd
from .schema import finalize

SERVICES = ["nova-api", "nova-scheduler", "nova-compute", "nova-conductor"]
UPSTREAM = ["nova-scheduler", "nova-compute", "nova-conductor"]  # possible root causes

NORMAL = {
    "nova-api": [("N1", 'GET /v2/servers/detail HTTP/1.1" status: 200 time: {lat:.3f}', .6),
                 ("N2", 'POST /v2/os-server-external-events HTTP/1.1" status: 200 time: {lat:.3f}', .25),
                 ("N3", 'GET /v2/images HTTP/1.1" status: 200 time: {lat:.3f}', .15)],
    "nova-scheduler": [("N4", "Filter RamFilter returned {n} hosts; rpc time {lat:.3f}", .7),
                       ("N5", "Selected host weighed {n}; rpc time {lat:.3f}", .3)],
    "nova-compute": [("N6", "Auditing locally available compute resources; took {lat:.3f}s", .5),
                     ("N7", "Instance spawned successfully; took {lat:.3f}s", .3),
                     ("N8", "Final resource view: free_ram_mb={n}; took {lat:.3f}s", .2)],
    "nova-conductor": [("N9", "Instance state sync complete; rpc time {lat:.3f}", .8),
                       ("N10", "Updating instance_info_cache; rpc time {lat:.3f}", .2)],
}
ERRORS = {  # (template id, level, text, weight)
    "nova-api": [("E1", "ERROR", 'GET /v2/servers/detail HTTP/1.1" status: 503 time: {lat:.3f}', .6),
                 ("E2", "WARN", 'Request slow: status: 200 time: {lat:.3f}', .4)],
    "nova-scheduler": [("E3", "ERROR", "No valid host was found; rpc timeout after {lat:.3f}s", .5),
                       ("E4", "WARN", "Scheduler queue depth above threshold: {n}", .5)],
    "nova-compute": [("E5", "ERROR", "Timeout waiting for libvirt domain; took {lat:.3f}s", .5),
                     ("E6", "WARN", "Resource tracker lock held for {lat:.3f}s", .3),
                     ("E7", "ERROR", "Instance failed to spawn: connection reset; took {lat:.3f}s", .2)],
    "nova-conductor": [("E8", "ERROR", "RPC message timeout reply wait {lat:.3f}s", .6),
                       ("E9", "WARN", "DB reconnect attempt {n}; rpc time {lat:.3f}", .4)],
}
BASE_LAT = {"nova-api": .25, "nova-scheduler": .08, "nova-compute": 1.2, "nova-conductor": .05}


def _ramp(m, t0, ramp, dur):
    """0 before t0, linear 0->1 over `ramp` minutes, 1.6 during the outage, 0 after."""
    r = np.clip((m - t0) / ramp, 0, 1)
    out = (m >= t0 + ramp) & (m < t0 + ramp + dur)
    r = np.where(out, 1.6, r)
    return np.where(m >= t0 + ramp + dur, 0, r)


def generate(days=3, n_incidents=16, rate=9, seed=7, start="2017-05-16 00:00:00"):
    rng = np.random.default_rng(seed)
    T = days * 1440
    mins = np.arange(T)
    t_start = pd.Timestamp(start)
    # incidents, spaced out, leaving a quiet gap before the first
    slots = np.linspace(180, T - 120, n_incidents)
    incidents = []
    for i, s in enumerate(slots):
        t0 = int(s + rng.integers(-20, 20))
        ramp, dur = int(rng.integers(20, 31)), int(rng.integers(6, 11))
        incidents.append(dict(id=i, root=str(rng.choice(UPSTREAM)), t0=t0, ramp=ramp, dur=dur,
                              outage_start=t0 + ramp, outage_end=t0 + ramp + dur))
    inc = pd.DataFrame(incidents)

    pe = {s: np.full(T, 0.012) for s in SERVICES}   # error probability per minute
    lm = {s: np.ones(T) for s in SERVICES}          # latency multiplier
    vol = {s: np.full(T, float(rate)) * (1 + .25 * np.sin(2 * np.pi * mins / 1440)) for s in SERVICES}
    for _, r in inc.iterrows():
        for s in SERVICES:
            if s == r.root:
                lag, amp = 0, 1.0
            else:
                lag, amp = (3 if s == "nova-api" else 2 + int(rng.integers(0, 3))), .55
            rr = _ramp(mins - lag, r.t0, r.ramp, r.dur)
            pe[s] = np.maximum(pe[s], .012 + amp * .32 * rr)
            lm[s] = np.maximum(lm[s], 1 + amp * 4 * rr)
    # decoys: benign volume spikes and brief error blips that do NOT lead to outage
    for _ in range(8):
        s, m0 = rng.choice(SERVICES), int(rng.integers(60, T - 60))
        vol[s][m0:m0 + 6] *= 3
    for _ in range(6):
        s, m0 = rng.choice(SERVICES), int(rng.integers(60, T - 60))
        pe[s][m0:m0 + 2] = np.maximum(pe[s][m0:m0 + 2], .2)

    frames = []
    for s in SERVICES:
        n = rng.poisson(vol[s])
        mi = np.repeat(mins, n)
        N = mi.size
        is_err = rng.random(N) < pe[s][mi]
        lat = rng.lognormal(np.log(BASE_LAT[s]), .35, N) * lm[s][mi]
        ts = t_start + pd.to_timedelta(mi * 60 + rng.random(N) * 60, unit="s")
        nt = NORMAL[s]; et = ERRORS[s]
        pick_n = rng.choice(len(nt), N, p=[w for *_, w in nt])
        pick_e = rng.choice(len(et), N, p=[w for *_, w in et])
        tid, lvl, txt = [], [], []
        for k in range(N):
            if is_err[k]:
                e = et[pick_e[k]]; tid.append(e[0]); lvl.append(e[1]); txt.append(e[2])
            else:
                e = nt[pick_n[k]]; tid.append(e[0]); lvl.append("INFO"); txt.append(e[1])
        nn = rng.integers(1, 40, N)
        msg = [tx.format(lat=l, n=int(k)) for tx, l, k in zip(txt, lat, nn)]
        status = np.where(pd.Series(tid).isin(["E1"]).values, 503, 200)
        frames.append(pd.DataFrame({"ts": ts, "service": s, "level": lvl, "template_id": tid,
                                    "template": txt, "message": msg, "latency": lat,
                                    "status": np.where(s == "nova-api", status, np.nan),
                                    "source": "synthetic"}))
    ev = finalize(pd.concat(frames, ignore_index=True))
    ev["line_id"] = np.arange(1, len(ev) + 1)
    inc["outage_start_ts"] = t_start + pd.to_timedelta(inc.outage_start, unit="m")
    inc["outage_end_ts"] = t_start + pd.to_timedelta(inc.outage_end, unit="m")
    inc["precursor_start_ts"] = t_start + pd.to_timedelta(inc.t0, unit="m")
    return ev, inc
