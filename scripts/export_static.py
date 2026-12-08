"""Export the API's answers as static JSON for the GitHub Pages dashboard.

Writes web/public/data/: scenarios.json, metrics.json, timeline/<id>.json and
snap/<id>/{index.json, 0.json, 1.json, ...} with one snapshot per timeline step (chunked).
The browser reads these instead of calling FastAPI; the offline Advisor runs in the browser.
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LOGPULSE_OFFLINE"] = "1"
from api import main as api  # noqa: E402

OUT = ROOT / "web/public/data"
CHUNK = 120


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), default=str))


def main():
    t0 = time.time()
    sc = api.scenarios()
    dump(OUT / "scenarios.json", sc)
    dump(OUT / "metrics.json", api.metrics())
    for s in sc:
        name = s["id"]
        tl = api.timeline(name)
        dump(OUT / f"timeline/{name}.json", tl)
        snaps = [api.snapshot(name, t) for t in tl["t"]]
        times = [x["t"] for x in snaps]
        dump(OUT / f"snap/{name}/index.json", dict(t=times, chunk=CHUNK))
        for i in range(0, len(snaps), CHUNK):
            dump(OUT / f"snap/{name}/{i // CHUNK}.json", snaps[i:i + CHUNK])
        print(f"{name}: {len(snaps)} snapshots ({time.time() - t0:.0f}s)", flush=True)
    size = sum(f.stat().st_size for f in OUT.rglob("*.json")) / 1e6
    print(f"done: {size:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
