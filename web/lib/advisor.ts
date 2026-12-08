// Offline Advisor, ported line for line from logpulse/advisor.py (_answer_offline) so the
// static GitHub Pages demo answers exactly like the API's offline mode.
import type { Snapshot } from "./api";

const INTENTS: [string, string[]][] = [
  ["action", ["what should", "what to do", "do now", "fix", "action", "recommend", "mitigat", "next step"]],
  ["root", ["root cause", "which service", "what service", "where", "who started", "origin"]],
  ["status", ["anything abnormal", "abnormal", "status", "healthy", "health", "normal", "going on", "overview"]],
  ["risk", ["risk", "predict", "when will", "how long", "time to failure", "forecast", "likely to fail"]],
  ["why", ["why", "failing", "cause", "explain", "happening"]],
];
const FEATURE_NAMES: Record<string, string> = {
  error_rate: "error rate", lat_p95: "p95 latency", n_5xx: "5xx count", rare_templates: "rare log templates",
  volume: "log volume", z_error_rate: "error-rate z-score", z_lat_p95: "latency z-score",
  m5: "5-min mean", m15: "15-min mean", slope10: "10-min trend",
};

const MISSING_METRICS: Record<string, string> = { cpu: "CPU", memory: "memory", ram: "memory", "disk usage": "disk usage", "network bandwidth": "network bandwidth" };

export function intentOf(question: string) {
  const q = question.toLowerCase();
  return INTENTS.find(([, keys]) => keys.some(k => q.includes(k)))?.[0] ?? "why";
}

function prettyFeature(f: string) {
  if (f === "max_z") return "largest z-score across services";
  if (f === "n_services_anom") return "number of anomalous services";
  if (!f.includes("__")) return f;
  const [svc, ...rest] = f.split("__");
  return `${svc} ` + rest.map(r => FEATURE_NAMES[r] || r).join(" ");
}

const f2 = (x: number) => x.toFixed(2);
const fmtEv = (ev: Snapshot["evidence"], n = 2) =>
  ev.slice(0, n).map(e => `line ${e.line_id}: ${e.service} ${e.level} "${e.message.slice(0, 90)}"`).join("; ");

export function answerOffline(question: string, snap: Snapshot) {
  const intent = intentOf(question);
  const anomalies = snap.services.filter(s => s.is_anomaly);
  const pred = snap.prediction, corr = snap.correlation, rec = snap.recommendation, ev = snap.evidence;
  const used = ["query_anomalies"];
  if (pred) used.push("predict_risk");
  const risky = !!pred && pred.risk >= 0.3;
  const cites = (t: string) => Array.from(new Set(Array.from(t.matchAll(/line (\d+)/g), m => +m[1]))).sort((a, b) => a - b);
  if (!anomalies.length && !risky) {
    const inst = snap.instance_anomalies || [];
    if (inst.length) {
      const a = inst[inst.length - 1];
      return { answer: `No service-wide anomaly right now, but instance ${a.instance.slice(0, 8)} was slow: ${a.reason}.`, tools_used: used, citations: [], intent };
    }
    const risk = pred ? ` Predicted risk is ${pred.risk_level} (${f2(pred.risk)}).` : "";
    return { answer: "Everything looks normal: no service is outside its baseline." + risk, tools_used: used, citations: [], intent };
  }
  const root = corr.root_cause;
  const rs = snap.services.find(s => s.service === root);
  const others = anomalies.map(a => a.service).filter(s => s !== root);
  const parts: string[] = [];
  const rootSentence = () => {
    if (!root || !rs) return null;
    used.push("get_graph");
    const what = rs.symptom === "errors" && rs.error_rate_x ? `error rate ${rs.error_rate_x}x baseline`
      : rs.lat_p95_x ? `p95 latency ${rs.lat_p95_x}x baseline` : rs.top_metric;
    return `${root} is the most likely root cause (${what}; it degraded first, confidence ${f2(corr.confidence)}).`;
  };
  const riskSentence = () => {
    if (!pred) return null;
    const t = pred.time_to_failure_min ? `, failure expected in about ${Math.round(pred.time_to_failure_min)} min` : "";
    const h = pred.horizon_min ? ` in the next ${pred.horizon_min} min` : "";
    return `Risk ${pred.risk_level} (${f2(pred.risk)}${h})${t}.`;
  };
  const patternSentence = () => (pred && pred.patterns && pred.patterns.length ? `Risk pattern: ${pred.patterns.join(", ")}.` : null);
  const counterfactual = () => {
    if (!pred || !pred.counterfactuals.length) return null;
    const cf = pred.counterfactuals[0];
    return `If ${cf.service} were back to normal, risk would drop to ${f2(cf.risk_if_normal)}.`;
  };
  const push = (...xs: (string | null)[]) => xs.forEach(x => { if (x) parts.push(x); });
  if (intent === "action") {
    push(rootSentence());
    if (!rec) push("No runbook action yet: no service is clearly the source.");
    else {
      used.push("lookup_runbook");
      push("What to do: " + rec.actions.slice(0, 3).map((a, i) => `${i + 1}) ${a}`).join("; ")
        + `. Confidence ${f2(rec.confidence)}, expected recovery about ${rec.expected_recovery_min} min.`);
      if (rec.impact) push(`Impact: ${rec.impact.summary}.`);
    }
    if (ev.length) { used.push("get_evidence"); push("Based on " + fmtEv(ev, 1) + "."); }
  } else if (intent === "root") {
    push(rootSentence() || "No single service stands out as the source yet.");
    if (others.length) push(`Affected downstream: ${others.join(", ")}.`);
    if (ev.length) { used.push("get_evidence"); push("Evidence: " + fmtEv(ev) + "."); }
  } else if (intent === "status") {
    push(`${anomalies.length} service(s) outside their baseline: ${anomalies.map(a => a.service).join(", ") || "none"}.`);
    push(riskSentence(), rootSentence());
  } else if (intent === "risk") {
    push(riskSentence(), patternSentence());
    if (pred && pred.top_features.length) {
      const f = pred.top_features.slice(0, 3).filter(x => x.contribution > 0).map(x => prettyFeature(x.feature));
      if (f.length) push("Main risk drivers: " + f.join(", ") + ".");
    }
    push(counterfactual());
  } else {
    push(rootSentence());
    if (others.length) push(`Downstream impact on ${others.join(", ")}.`);
    push(riskSentence(), patternSentence());
    if (ev.length) { used.push("get_evidence"); push("Evidence: " + fmtEv(ev) + "."); }
    if (pred && pred.top_features.length) {
      const f = pred.top_features.slice(0, 2).filter(x => x.contribution > 0.05).map(x => prettyFeature(x.feature));
      if (f.length) push("Main risk drivers: " + f.join(", ") + ".");
    }
    push(counterfactual());
  }
  const missing = Object.entries(MISSING_METRICS).find(([k]) => new RegExp(`\\b${k}\\b`).test(question.toLowerCase()))?.[1];
  if (missing) parts.unshift(`These logs have no ${missing} metric, so I can't measure it directly; here is what the logs do show.`);
  const text = parts.join(" ").trim();
  return { answer: text, tools_used: Array.from(new Set(used)), citations: cites(text), intent };
}
