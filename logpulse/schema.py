"""The shared event schema every agent consumes (the 'data contract')."""
import pandas as pd

EVENT_COLS = ["line_id", "ts", "service", "level", "template_id", "template",
              "message", "latency", "status", "source"]


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    for c in EVENT_COLS:
        if c not in df:
            df[c] = None
    df["ts"] = pd.to_datetime(df["ts"])
    df["level"] = df["level"].replace({"WARNING": "WARN", "FATAL": "ERROR", "SEVERE": "ERROR"})
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    return df
