"""Fast regex template miner (Drain-like masking). Used for the full BGL/OpenStack files,
where running Drain3 over millions of lines would be slow. Variables -> <*>."""
import re

_MASKS = [
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<UUID>"),
    (re.compile(r"\breq-[0-9a-f-]+"), "<REQ>"),
    (re.compile(r"\bR\d+-M\d+-N\w+(-[A-Z]:J\d+-U\d+)?\b"), "<NODE>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"\b\d+\.\d+\.\d+\.\d+(:\d+)?\b"), "<IP>"),
    (re.compile(r"(/[\w.\-]+)+"), "<PATH>"),
    (re.compile(r"[-+]?\b\d+(\.\d+)?\b"), "<*>"),
]


def template_of(msg: str) -> str:
    s = msg
    for rx, rep in _MASKS:
        s = rx.sub(rep, s)
    return re.sub(r"\s+", " ", s).strip()[:200]
