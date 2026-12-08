"""Advisor Agent: answers questions about the system, grounded in the other agents' outputs.

Two modes:
  * Claude (when ANTHROPIC_API_KEY or an `ant auth login` profile is available): a tool-use
    loop where Claude calls query_anomalies / get_evidence / get_graph / predict_risk /
    lookup_runbook and must cite evidence line ids. Models supply facts; the LLM phrases them.
  * Offline: a deterministic intent router that builds the same answer from the same tools.
"""
import json
import os
import re

MODEL = os.environ.get("LOGPULSE_MODEL", "claude-opus-5-5")

SYSTEM = (
    "You are the LogPulse Advisor, an SRE assistant. Answer using ONLY facts returned by your tools; "
    "never invent numbers, services or log lines. Call the tools you need first. "
    "Cite evidence as (line <id>). Structure: one-sentence answer, then 'Why' with the evidence, "
    "then 'What to do' with runbook actions, the confidence, and the expected recovery time. "
    "Keep it under 150 words. If the tools show nothing abnormal, say so plainly."
)

TOOLS = [
    {"name": "query_anomalies", "description": "Services that are anomalous at the current time, with anomaly score, z-score, the metric that moved, and how many times above baseline error rate and p95 latency are.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "get_evidence", "description": "Top log lines supporting the current anomalies (errors first, then slowest), each with a line id to cite.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "get_graph", "description": "Root-cause analysis: ranked services by who degraded first, lagged dependency edges, and confidence.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "predict_risk", "description": "Predicted failure risk in the next horizon, risk level, time to failure, top contributing features (SHAP) and per-service counterfactuals (risk if that service were normal).",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "lookup_runbook", "description": "Runbook actions and expected recovery time for a service and symptom.",
     "input_schema": {"type": "object", "properties": {"service": {"type": "string"}, "symptom": {"type": "string", "enum": ["errors", "latency"]}},
                      "required": ["service", "symptom"], "additionalProperties": False}},
]


def tool_impl(snap, name, args):
    from .pipeline import runbook_for
    if name == "query_anomalies":
        return [s for s in snap["services"] if s["is_anomaly"]] or {"status": "no active anomalies", "services": snap["services"]}
    if name == "get_evidence":
        return snap["evidence"] or {"status": "no evidence lines in the current window"}
    if name == "get_graph":
        c = snap["correlation"]
        return {"root_cause": c["root_cause"], "confidence": c["confidence"], "ranking": c["ranking"], "edges": c["edges"]}
    if name == "predict_risk":
        return snap["prediction"] or {"status": "no predictor for this scenario"}
    if name == "lookup_runbook":
        return runbook_for(args.get("service", "_default"), args.get("symptom", "errors"))
    return {"error": f"unknown tool {name}"}


def llm_available():
    if os.environ.get("LOGPULSE_OFFLINE"):
        return False
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return os.path.exists(os.path.expanduser("~/.config/anthropic"))


def answer(question, snap):
    if llm_available():
        try:
            return dict(mode="claude", **_answer_claude(question, snap))
        except Exception as e:  # network/auth problems -> still answer
            out = _answer_offline(question, snap)
            out["note"] = f"Claude unavailable ({type(e).__name__}); offline answer."
            return dict(mode="offline", **out)
    return dict(mode="offline", **_answer_offline(question, snap))


def _answer_claude(question, snap):
    import anthropic
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": f"Scenario: {snap['scenario']}, time {snap['t']}.\nQuestion: {question}"}]
    used = []
    for _ in range(8):
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=4000, system=SYSTEM, tools=TOOLS, messages=messages,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("refusal")
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return dict(answer=text, tools_used=used, citations=_cites(text))
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                used.append(b.name)
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(tool_impl(snap, b.name, b.input or {}), default=str)})
        messages.append({"role": "user", "content": results})
    raise RuntimeError("too many tool rounds")


def _cites(text):
    return sorted({int(x) for x in re.findall(r"line (\d+)", text)})


def _fmt_ev(ev, n=2):
    return "; ".join(f"line {e['line_id']}: {e['service']} {e['level']} \"{e['message'][:90]}\"" for e in ev[:n])


INTENTS = [  # first match wins
    ("action", ("what should", "what to do", "do now", "fix", "action", "recommend", "mitigat", "next step")),
    ("root", ("root cause", "which service", "what service", "where", "who started", "origin")),
    ("status", ("anything abnormal", "abnormal", "status", "healthy", "health", "normal", "going on", "overview")),
    ("risk", ("risk", "predict", "when will", "how long", "time to failure", "forecast", "likely to fail")),
    ("why", ("why", "failing", "cause", "explain", "happening")),
]


FEATURE_NAMES = {"error_rate": "error rate", "lat_p95": "p95 latency", "n_5xx": "5xx count", "rare_templates": "rare log templates",
                 "volume": "log volume", "z_error_rate": "error-rate z-score", "z_lat_p95": "latency z-score",
                 "m5": "5-min mean", "m15": "15-min mean", "slope10": "10-min trend"}


def pretty_feature(f):
    if f == "max_z":
        return "largest z-score across services"
    if f == "n_services_anom":
        return "number of anomalous services"
    if "__" not in f:
        return f
    svc, *rest = f.split("__")
    return f"{svc} " + " ".join(FEATURE_NAMES.get(r, r) for r in rest)


def intent_of(question):
    q = question.lower()
    return next((name for name, keys in INTENTS if any(k in q for k in keys)), "why")


def _answer_offline(question, snap):
    """Deterministic Advisor: same tools, answer shaped by the question's intent."""
    intent = intent_of(question)
    anomalies = tool_impl(snap, "query_anomalies", {})
    anomalies = anomalies if isinstance(anomalies, list) else []
    pred, corr, rec, ev = snap.get("prediction"), snap["correlation"], snap.get("recommendation"), snap["evidence"]
    used = ["query_anomalies"]
    if pred:
        used.append("predict_risk")
    risky = bool(pred and pred["risk"] >= 0.3)
    if not anomalies and not risky:
        inst = snap.get("instance_anomalies") or []
        if inst:
            a = inst[-1]
            return dict(answer=f"No service-wide anomaly right now, but instance {a['instance'][:8]} was slow: {a['reason']}.",
                        tools_used=used, citations=[], intent=intent)
        risk = f" Predicted risk is {pred['risk_level']} ({pred['risk']:.2f})." if pred else ""
        return dict(answer="Everything looks normal: no service is outside its baseline." + risk,
                    tools_used=used, citations=[], intent=intent)

    root = corr.get("root_cause")
    rs = next((s for s in snap["services"] if s["service"] == root), None)
    others = [a["service"] for a in anomalies if a["service"] != root]
    parts = []

    def root_sentence():
        if not (root and rs):
            return None
        used.append("get_graph")
        what = (f"error rate {rs['error_rate_x']}x baseline" if rs["symptom"] == "errors" and rs["error_rate_x"]
                else f"p95 latency {rs['lat_p95_x']}x baseline" if rs["lat_p95_x"] else rs["top_metric"])
        return f"{root} is the most likely root cause ({what}; it degraded first, confidence {corr['confidence']:.2f})."

    def pattern_sentence():
        return f"Risk pattern: {', '.join(pred['patterns'])}." if pred and pred.get("patterns") else None

    def risk_sentence():
        if not pred:
            return None
        t = f", failure expected in about {pred['time_to_failure_min']:.0f} min" if pred.get("time_to_failure_min") else ""
        h = f" in the next {pred['horizon_min']} min" if pred.get("horizon_min") else ""
        return f"Risk {pred['risk_level']} ({pred['risk']:.2f}{h}){t}."

    def why_lines():
        out = []
        if ev:
            used.append("get_evidence")
            out.append("Evidence: " + _fmt_ev(ev) + ".")
        if pred and pred.get("top_features"):
            f = [pretty_feature(x["feature"]) for x in pred["top_features"][:2] if x["contribution"] > 0.05]
            if f:
                out.append("Main risk drivers: " + ", ".join(f) + ".")
        if pred and pred.get("counterfactuals"):
            cf = pred["counterfactuals"][0]
            out.append(f"If {cf['service']} were back to normal, risk would drop to {cf['risk_if_normal']:.2f}.")
        return out

    def action_lines():
        if not rec:
            return ["No runbook action yet: no service is clearly the source."]
        used.append("lookup_runbook")
        out = ["What to do: " + "; ".join(f"{i + 1}) {a}" for i, a in enumerate(rec["actions"][:3]))
               + f". Confidence {rec['confidence']:.2f}, expected recovery about {rec['expected_recovery_min']} min."]
        if rec.get("impact"):
            out.append(f"Impact: {rec['impact']['summary']}.")
        return out

    if intent == "action":
        parts += [x for x in (root_sentence(),) if x] + action_lines()
        if ev:
            used.append("get_evidence")
            parts.append("Based on " + _fmt_ev(ev, 1) + ".")
    elif intent == "root":
        parts += [root_sentence() or "No single service stands out as the source yet."]
        if others:
            parts.append(f"Affected downstream: {', '.join(others)}.")
        if ev:
            used.append("get_evidence")
            parts.append("Evidence: " + _fmt_ev(ev) + ".")
    elif intent == "status":
        names = ", ".join(a["service"] for a in anomalies) or "none"
        parts.append(f"{len(anomalies)} service(s) outside their baseline: {names}.")
        parts += [x for x in (risk_sentence(), root_sentence()) if x]
    elif intent == "risk":
        parts += [x for x in (risk_sentence(), pattern_sentence()) if x]
        if pred and pred.get("top_features"):
            parts.append("Main risk drivers: " + ", ".join(pretty_feature(x["feature"]) for x in pred["top_features"][:3] if x["contribution"] > 0) + ".")
        if pred and pred.get("counterfactuals"):
            cf = pred["counterfactuals"][0]
            parts.append(f"If {cf['service']} were back to normal, risk would drop to {cf['risk_if_normal']:.2f}.")
    else:  # why
        parts += [x for x in (root_sentence(),) if x]
        if others:
            parts.append(f"Downstream impact on {', '.join(others)}.")
        parts += [x for x in (risk_sentence(), pattern_sentence()) if x] + why_lines()
    missing = _missing_metric(question)
    if missing:
        parts.insert(0, f"These logs have no {missing} metric, so I can't measure it directly; here is what the logs do show.")
    text = " ".join(parts)
    return dict(answer=text.strip(), tools_used=list(dict.fromkeys(used)), citations=_cites(text), intent=intent)


MISSING_METRICS = {"cpu": "CPU", "memory": "memory", "ram": "memory", "disk usage": "disk usage", "network bandwidth": "network bandwidth"}


def _missing_metric(question):
    q = question.lower()
    return next((v for k, v in MISSING_METRICS.items() if re.search(rf"\b{k}\b", q)), None)
