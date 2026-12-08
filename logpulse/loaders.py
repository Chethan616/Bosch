"""Loaders that turn Loghub *structured* CSVs into the shared event schema.

Works for the 2k GitHub samples and for the full files (pass the full
`*_structured.csv`; produce it with Drain3 first if you only have raw logs).
"""
import pandas as pd
from .schema import finalize


def load_openstack(path):
    d = pd.read_csv(path)
    d["ts"] = pd.to_datetime(d["Date"] + " " + d["Time"])
    d["service"] = d["Logrecord"].str.extract(r"^([\w-]+?)\.log")[0]
    d["latency"] = pd.to_numeric(d["Content"].str.extract(r"time: ([\d.]+)")[0], errors="coerce")
    d["status"] = pd.to_numeric(d["Content"].str.extract(r"status: (\d+)")[0], errors="coerce")
    out = pd.DataFrame({"line_id": d["LineId"], "ts": d["ts"], "service": d["service"],
                        "level": d["Level"], "template_id": d["EventId"],
                        "template": d["EventTemplate"], "message": d["Content"],
                        "latency": d["latency"], "status": d["status"], "source": "openstack"})
    return finalize(out)


def load_hdfs(path):
    d = pd.read_csv(path, dtype={"Date": str, "Time": str})
    d["ts"] = pd.to_datetime(d["Date"] + d["Time"].str.zfill(6), format="%y%m%d%H%M%S")
    out = pd.DataFrame({"line_id": d["LineId"], "ts": d["ts"], "service": d["Component"],
                        "level": d["Level"], "template_id": d["EventId"],
                        "template": d["EventTemplate"], "message": d["Content"], "source": "hdfs"})
    out["block"] = d["Content"].str.extract(r"(blk_-?\d+)")[0]
    return finalize(out)


def load_bgl(path):
    d = pd.read_csv(path)
    out = pd.DataFrame({"line_id": d["LineId"], "ts": pd.to_datetime(d["Timestamp"], unit="s"),
                        "service": d["Component"], "level": d["Level"], "template_id": d["EventId"],
                        "template": d["EventTemplate"], "message": d["Content"], "source": "bgl"})
    out["alert"] = d["Label"].ne("-")  # ground-truth label: NEVER a model input
    return finalize(out)


LOADERS = {"openstack": load_openstack, "hdfs": load_hdfs, "bgl": load_bgl}
