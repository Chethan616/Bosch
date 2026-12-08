"""Advisor evaluation: does the Advisor give correct, grounded answers?

Data: a fresh simulated set (seed 21, 2 days, 10 incidents) that no model, threshold or setting
was tuned on. The whole agent graph runs (Detector -> Correlator -> Predictor -> Recommender ->
Advisor). At 5 minutes before each outage the Advisor gets 10 questions (5 kinds x 2 phrasings);
at quiet times far from any incident it gets 2 questions, to measure false alarms.

Scores (automatic, against the simulator's labels and the agents' data):
  root cause correct   first service named in the answer is the true root (why / root / action)
  evidence cited       answer cites at least one log line (why / root)
  citations valid      cited line exists, belongs to an anomalous service, and is from the last 10 min
  action correct       answer contains a runbook action for the true root service (action)
  confidence+recovery  answer states a confidence and an expected recovery time (action)
  risk consistent      risk level in the answer equals the Predictor's level (risk / why / status)
  warned               answer reports risk MEDIUM or HIGH before the outage (risk)
  hallucinated names   services named in the answer that do not exist
  quiet false alarms   at quiet times, the answer claims something is wrong

Modes: offline always; Claude too when an API key is available (python train/eval_advisor.py --claude).
"""
import json, re, sys, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from logpulse import advisor
from logpulse.pipeline import RUNBOOK, Scenario
from logpulse.synth import SERVICES, generate

QUESTIONS = {
    "why": ["Why is it failing?", "What is going wrong?"],
    "action": ["What should I do?", "How do I fix this?"],
    "root": ["Which service is the root cause?", "Where did the problem start?"],
    "status": ["Is anything abnormal right now?", "Give me a status overview."],
    "risk": ["What is the risk of an outage?", "Will something fail soon?"],
}
QUIET_Q = ["Is anything abnormal right now?", "Why is it failing?"]
NAME_RX = re.compile(r"\b(nova-[a-z]+|[a-z]+-(?:api|compute|conductor|scheduler|service|db))\b")


def services_named(text):
    return [m.group(1) for m in NAME_RX.finditer(text)]


def score(kind, ans, snap, inc, ev_by_id):
    text, t = ans["answer"], pd.Timestamp(snap["t"])
    named = services_named(text)
    anomalous = {s["service"] for s in snap["services"] if s["is_anomaly"]} | {e["service"] for e in snap["evidence"]}
    cites = [int(x) for x in re.findall(r"line (\d+)", text)]
    valid = []
    for c in cites:
        e = ev_by_id.get(c)
        valid.append(e is not None and e["service"] in anomalous and t - pd.Timedelta(minutes=10) <= e["ts"] <= t + pd.Timedelta(minutes=1))
    r = dict(kind=kind, n_cites=len(cites), n_valid=int(sum(valid)), hallucinated=[n for n in named if n not in SERVICES])
    if kind in ("why", "root", "action"):
        r["root_correct"] = bool(named) and named[0] == inc.root
    if kind in ("why", "root"):
        r["cites_evidence"] = len(cites) > 0
    if kind == "action":
        acts = [a for sym in RUNBOOK.get(inc.root, {}).values() for a in sym["actions"]]
        r["action_correct"] = any(a.lower() in text.lower() for a in acts)
        r["confidence_and_recovery"] = bool(re.search(r"confidence", text, re.I) and re.search(r"recover", text, re.I))
    if kind in ("risk", "why", "status") and snap.get("prediction"):
        lv = snap["prediction"]["risk_level"]
        said = re.findall(r"\b(HIGH|MEDIUM|LOW)\b", text.upper())
        r["risk_consistent"] = bool(said) and said[0] == lv
        if kind == "risk":
            r["warned"] = bool(said) and said[0] in ("HIGH", "MEDIUM")
    return r


NORMAL_RX = re.compile(r"(looks normal|no (active )?anomal|nothing (is )?abnormal|no service is outside|within (their )?baseline|no service-wide anomaly)", re.I)


def quiet_alarm(text):
    """True when the answer claims a problem at a quiet time."""
    return not NORMAL_RX.search(text)


def summarise(rows, quiet):
    df = pd.DataFrame(rows)
    pct = lambda c, m=None: round(float(df.loc[m if m is not None else df.index, c].dropna().astype(float).mean()), 3) if c in df else None
    tot_c, tot_v = int(df["n_cites"].sum()), int(df["n_valid"].sum())
    out = dict(
        questions=int(len(df)), quiet_questions=int(len(quiet)),
        root_cause_correct=pct("root_correct"), cites_evidence=pct("cites_evidence"),
        citations=tot_c, citation_precision=round(tot_v / tot_c, 3) if tot_c else None,
        action_correct=pct("action_correct"), confidence_and_recovery=pct("confidence_and_recovery"),
        risk_consistent=pct("risk_consistent"), warned_before_outage=pct("warned"),
        hallucinated_service_names=int(sum(len(h) for h in df["hallucinated"])),
        quiet_false_alarm_rate=round(float(np.mean(quiet)), 3) if quiet else None,
        by_kind={k: {c: pct(c, df["kind"] == k) for c in ("root_correct", "cites_evidence", "action_correct", "risk_consistent", "warned")
                     if c in df and df.loc[df["kind"] == k, c].notna().any()} for k in QUESTIONS})
    return out


def run(mode):
    import os
    if mode == "offline":
        os.environ["LOGPULSE_OFFLINE"] = "1"
    else:
        os.environ.pop("LOGPULSE_OFFLINE", None)
        if not advisor.llm_available():
            return None
    ev, inc = generate(days=2, n_incidents=10, seed=21)
    P = joblib.load(ROOT / "models/synthetic_predictor.joblib")
    sc = Scenario("eval", "Advisor evaluation", ev, inc, predictor=P)
    ev_by_id = {int(r.line_id): dict(service=r.service, ts=r.ts) for r in ev.itertuples()}
    rows, examples, t0 = [], [], time.time()
    for r in inc.itertuples():
        t = r.outage_start_ts - pd.Timedelta(minutes=5)
        for kind, qs in QUESTIONS.items():
            for q in qs:
                ans, snap = sc.ask(q, t)
                if ans.get("mode") != mode:
                    return None   # Claude unreachable: do not report offline answers as Claude's
                s = score(kind, ans, snap, r, ev_by_id)
                rows.append(dict(s, incident=int(r.id), question=q))
                if r.id == inc.id.iloc[0] and q == qs[0]:
                    examples.append(dict(question=q, t=str(t), true_root=r.root, answer=ans["answer"], tools=ans["tools_used"]))
    # quiet times: >= 60 min from any incident window, every 30 min
    busy = pd.Series(False, index=sc.times())
    for r in inc.itertuples():
        busy[r.precursor_start_ts - pd.Timedelta(minutes=60):r.outage_end_ts + pd.Timedelta(minutes=60)] = True
    calm = busy[~busy].index[150::30][:40]
    quiet, quiet_ex = [], []
    for t in calm:
        for q in QUIET_Q:
            ans, _ = sc.ask(q, t)
            quiet.append(bool(quiet_alarm(ans["answer"])))
            if len(quiet_ex) < 2:
                quiet_ex.append(dict(question=q, t=str(t), answer=ans["answer"]))
    res = summarise(rows, quiet)
    res.update(incidents=int(len(inc)), seconds=round(time.time() - t0, 1), examples=examples + quiet_ex)
    return res


def main():
    out = dict(dataset="Simulated cascades, fresh set (seed 21, 2 days, 10 incidents), never used for training or tuning",
               method=__doc__.split("Modes:")[0].strip(), modes={})
    for mode in (["offline", "claude"] if "--claude" in sys.argv else ["offline"]):
        r = run(mode)
        if r:
            out["modes"][mode] = r
            print(mode, json.dumps({k: v for k, v in r.items() if k not in ("examples", "by_kind")}, indent=1), flush=True)
        else:
            print(mode, "skipped (no API key or Claude unreachable)")
    p = ROOT / "outputs/metrics/advisor.json"
    if p.exists() and "--claude" not in sys.argv:   # keep an earlier Claude run if this one is offline only
        old = json.loads(p.read_text()).get("modes", {})
        if "claude" in old:
            out["modes"]["claude"] = old["claude"]
    p.write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
