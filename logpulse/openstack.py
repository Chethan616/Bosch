"""Full OpenStack logs (normal1, normal2, abnormal) -> events with service, instance, latency."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from .templating import template_of
from .schema import finalize

LINE = re.compile(r"^(\S+) (\S+ \S+) (\d+) (\w+) (\S+) (?:\[([^\]]*)\] )?(.*)$")
INST = re.compile(r"\[instance: ([0-9a-f-]{36})\]")


def parse_file(path, part):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            m = LINE.match(line.rstrip("\n"))
            if not m:
                continue
            rec, ts, pid, lvl, comp, ctx, msg = m.groups()
            rows.append((f"{part}:{i}", rec.split(".log")[0], ts, lvl, comp, msg))
    d = pd.DataFrame(rows, columns=["line_id", "service", "ts", "level", "component", "message"])
    d["part"] = part
    return d


def load_full(raw_dir):
    raw = Path(raw_dir)
    d = pd.concat([parse_file(raw / f"openstack_{p}.log", p) for p in ("normal1", "normal2", "abnormal")],
                  ignore_index=True)
    d["instance"] = d["message"].str.extract(INST)[0]
    d["latency"] = pd.to_numeric(d["message"].str.extract(r"time: ([\d.]+)")[0], errors="coerce")
    took = pd.to_numeric(d["message"].str.extract(r"Took ([\d.]+) seconds")[0], errors="coerce")
    d["latency"] = d["latency"].fillna(took)
    d["status"] = pd.to_numeric(d["message"].str.extract(r"status: (\d+)")[0], errors="coerce")
    uniq = pd.Series(d["message"].unique())
    tm = dict(zip(uniq, uniq.map(template_of)))
    d["template"] = d["message"].map(tm)
    d["template_id"] = "T" + pd.Series(pd.factorize(d["template"])[0]).astype(str)
    d["source"] = "openstack"
    labels = (raw / "anomaly_labels.txt").read_text().split()
    bad = {x for x in labels if re.fullmatch(r"[0-9a-f-]{36}", x)}
    d["bad_instance"] = d["instance"].isin(bad)
    return finalize(d), bad
