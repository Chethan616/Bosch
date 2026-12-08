"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import LineChart from "@/components/LineChart";
import RootCauseGraph from "@/components/RootCauseGraph";
import { get, post, fmtTime, type ScenarioInfo, type Snapshot, type Timeline } from "@/lib/api";

const COLORS = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"];
const HEX = ["#007BC0", "#E17A00", "#9E2896", "#00884A"];
const QUESTIONS = ["Why is it failing?", "What should I do?", "Which service is the root cause?", "Is anything abnormal right now?"];
type Msg = { who: "user" | "bot"; text: string; meta?: string };

const FEATURE_NAMES: Record<string, string> = {
  error_rate: "error rate", lat_p95: "p95 latency", n_5xx: "5xx count", rare_templates: "rare log templates", volume: "log volume",
  z_error_rate: "error-rate z-score", z_lat_p95: "latency z-score", m5: "5-min mean", m15: "15-min mean", slope10: "10-min trend",
};
const prettyFeature = (f: string) => {
  if (f === "max_z") return "largest z-score across services";
  if (f === "n_services_anom") return "number of anomalous services";
  if (!f.includes("__")) return f;
  const [svc, ...rest] = f.split("__");
  return `${svc}: ${rest.map(r => FEATURE_NAMES[r] || r).join(", ")}`;
};

export default function Monitor() {
  const [scenarios, setScenarios] = useState<ScenarioInfo[]>([]);
  const [sid, setSid] = useState("cascade");
  const [tl, setTl] = useState<Timeline | null>(null);
  const [idx, setIdx] = useState(0);
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [err, setErr] = useState("");
  const [playing, setPlaying] = useState(false);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [q, setQ] = useState("");
  const [asking, setAsking] = useState(false);
  const chatEnd = useRef<HTMLDivElement>(null);

  useEffect(() => { get<ScenarioInfo[]>("/scenarios").then(setScenarios).catch(e => setErr(String(e))); }, []);
  const info = scenarios.find(s => s.id === sid);

  useEffect(() => {
    setTl(null); setSnap(null); setMsgs([]); setPlaying(false);
    get<Timeline>(`/timeline/${sid}`).then(t => {
      setTl(t);
      // start just before the first incident / bookmark so the story is visible
      const bm = scenarios.find(s => s.id === sid)?.bookmarks?.[0];
      let i = t.t.length - 1;
      if (bm) i = t.t.findIndex(x => x >= bm.t);
      if (sid === "bgl" && t.risk) i = t.risk.indexOf(Math.max(...t.risk));
      setIdx(i < 0 ? t.t.length - 1 : i);
    }).catch(e => setErr(String(e)));
  }, [sid, scenarios]);

  const tNow = tl?.t[idx];
  useEffect(() => {
    if (!tNow) return;
    const h = setTimeout(() => get<Snapshot>(`/snapshot/${sid}?t=${encodeURIComponent(tNow)}`).then(setSnap).catch(e => setErr(String(e))), 120);
    return () => clearTimeout(h);
  }, [sid, tNow]);

  useEffect(() => {
    if (!playing || !tl) return;
    const h = setInterval(() => setIdx(i => (i + 1 < tl.t.length ? i + 1 : i)), 350);
    return () => clearInterval(h);
  }, [playing, tl]);

  useEffect(() => { chatEnd.current?.scrollIntoView({ block: "nearest" }); }, [msgs]);

  const services = useMemo(() => Object.keys(tl?.services || {}).sort(), [tl]);
  const bands = useMemo(() => {
    if (!tl) return [];
    if (tl.incidents) return tl.incidents.map(r => ({ start: tl.t.findIndex(x => x >= r.start), end: tl.t.findIndex(x => x >= r.end), label: "outage" }));
    if (tl.alerts) return tl.alerts.flatMap((a, i) => (a > 0 ? [{ start: i, end: i + 1, label: "alert" }] : []));
    return [];
  }, [tl]);

  const ask = useCallback(async (question: string) => {
    if (!question.trim() || !tNow) return;
    setMsgs(m => [...m, { who: "user", text: question }]); setQ(""); setAsking(true);
    try {
      const r = await post<{ answer: string; mode: string; tools_used: string[]; note?: string }>("/advisor", { question, scenario: sid, t: tNow });
      setMsgs(m => [...m, { who: "bot", text: r.answer, meta: `${r.mode === "claude" ? "Claude" : "Offline"} · tools: ${r.tools_used.join(", ")}${r.note ? " · " + r.note : ""}` }]);
    } catch (e) {
      setMsgs(m => [...m, { who: "bot", text: `Could not reach the Advisor (${e}).` }]);
    } finally { setAsking(false); }
  }, [sid, tNow]);

  const p = snap?.prediction;
  const horizon = p?.horizon_min ?? 15;

  return (
    <>
      <h1>Monitor</h1>
      <p className="sub">{info?.description || "Loading scenarios..."}</p>
      {err && <p className="err">{err}. Is the API running on port 8000?</p>}

      <div className="toolbar">
        <select value={sid} onChange={e => setSid(e.target.value)} aria-label="Scenario">
          {scenarios.map(s => <option key={s.id} value={s.id}>{s.title}</option>)}
        </select>
        {info && info.bookmarks.length > 0 && tl && (
          <select value="" onChange={e => { const i = tl.t.findIndex(x => x >= e.target.value); if (i >= 0) setIdx(i); }} aria-label="Jump to">
            <option value="">Jump to...</option>
            {info.bookmarks.map(b => <option key={b.t} value={b.t}>{b.label}</option>)}
          </select>
        )}
        <button className="ghost" onClick={() => setIdx(i => Math.max(0, i - 1))} aria-label="Step back">&lsaquo;</button>
        <button onClick={() => setPlaying(v => !v)}>{playing ? "Pause" : "Replay"}</button>
        <button className="ghost" onClick={() => setIdx(i => Math.min((tl?.t.length ?? 1) - 1, i + 1))} aria-label="Step forward">&rsaquo;</button>
        <span className="mono">{tNow ? fmtTime(tNow) : ""}</span>
        {snap?.agent_trace && <span className="small muted" title="Agents run by the LangGraph orchestrator for this minute">Agents run: {snap.agent_trace.join(" → ")}</span>}
      </div>
      {tl && <input className="scrubber" type="range" min={0} max={tl.t.length - 1} value={idx} onChange={e => setIdx(+e.target.value)} aria-label="Time" />}

      <div className="grid g4 section">
        <div className="card kpi">
          <div className="label">Active anomalies</div>
          <div className="value">{snap ? (snap.scenario === "openstack" ? snap.active_anomalies + snap.instance_anomalies.length : snap.active_anomalies) : "-"}</div>
          <div className="note">{snap?.scenario === "openstack" ? `${snap.instance_anomalies.length} slow VM instance(s) so far` : `of ${snap?.services.length ?? "-"} ${snap?.services.length === 1 ? "service" : snap?.scenario === "bgl" ? "components with errors" : "services"}`}</div>
        </div>
        <div className="card kpi">
          <div className="label">Failure risk, next {horizon} min</div>
          <div className="value">{p ? <>{(p.risk * 100).toFixed(0)}% <span className={`badge ${p.risk_level}`}>{p.risk_level}</span></> : "n/a"}</div>
          <div className="note">{p ? (p.patterns && p.patterns.length ? `Pattern: ${p.patterns.join(", ")}` : "Calibrated probability") : "No labelled failures to train a predictor on"}</div>
        </div>
        <div className="card kpi">
          <div className="label">Time to failure</div>
          <div className="value">{p?.time_to_failure_min != null ? `~${Math.round(p.time_to_failure_min)} min` : "-"}</div>
          <div className="note">{p?.time_to_failure_min != null ? "Regression estimate" : "Shown when risk is Medium or High"}</div>
        </div>
        <div className="card kpi">
          <div className="label">Top root cause</div>
          <div className="value" style={{ fontSize: 22 }}>{snap?.root_cause ?? "-"}</div>
          <div className="note">{snap?.root_cause ? `Confidence ${snap.confidence.toFixed(2)}` : "Nothing correlated"}</div>
        </div>
      </div>

      {tl && (
        <div className={`grid ${services.length > 0 && tl.risk ? "g2" : ""} section`}>
          {services.length > 0 && (
            <div className="card">
              <h2>{sid === "bgl" ? "Alert detector (this window)" : "Anomaly score by service"}</h2>
              <div className="legend">{sid === "bgl" ? <span className="muted">Probability that the window holds an alert (text model on each line)</span>
                : services.map((s, i) => <span key={s}><span className="sw" style={{ background: COLORS[i % 4] }} />{s}</span>)}
                {bands.length > 0 && <span><span className="sw" style={{ background: "rgba(226,0,21,.15)", borderRadius: 0 }} />{sid === "bgl" ? "actual alert" : "outage"}</span>}</div>
              <LineChart t={tl.t} yMax={1} cursor={idx} onPick={setIdx} bands={bands}
                series={services.map((s, i) => ({ name: s, color: HEX[i % 4], values: tl.services![s] }))} />
            </div>
          )}
          {tl.risk && (
            <div className="card">
              <h2>Predicted failure risk</h2>
              <div className="legend"><span className="muted">Probability of {sid === "bgl" ? "an alert in the next 30 min" : "an outage in the next 15 min"}</span>
                {bands.length > 0 && <span><span className="sw" style={{ background: "rgba(226,0,21,.15)", borderRadius: 0 }} />{sid === "bgl" ? "actual alert" : "actual outage"}</span>}</div>
              <LineChart t={tl.t} yMax={1} cursor={idx} onPick={setIdx} bands={bands}
                threshold={sid === "bgl" ? { value: tl.threshold ?? 0.5, label: "alarm threshold" } : { value: 0.6, label: "HIGH" }}
                series={[{ name: "risk", color: "#004975", values: tl.risk }]} />
            </div>
          )}
          {!tl.risk && snap?.scenario === "openstack" && (
            <div className="card">
              <h2>Slow VM instances (instance detector)</h2>
              <InstanceTable snap={snap} />
            </div>
          )}
        </div>
      )}

      {snap && (
        <div className="grid g-main section">
          <div className="grid" style={{ alignContent: "start" }}>
            <div className="card">
              <h2>Service health</h2>
              <table>
                <thead><tr><th>Service</th><th>Status</th><th className="num">Anomaly score</th><th>What moved</th><th className="num">Log lines/min</th><th>Context</th></tr></thead>
                <tbody>
                  {snap.services.map(s => (
                    <tr key={s.service}>
                      <td><b>{s.service}</b></td>
                      <td>{s.is_anomaly ? <span className="badge HIGH">Anomalous</span> : <span className="badge LOW">Normal</span>}</td>
                      <td className="num">{s.anomaly_score.toFixed(2)}</td>
                      <td>{!s.is_anomaly ? <span className="muted">within baseline</span> :
                        s.symptom === "latency" && s.lat_p95_x ? `p95 latency ${s.lat_p95_x}x baseline` :
                        s.error_rate_x ? `error rate ${s.error_rate_x}x baseline` : s.top_metric}</td>
                      <td className="num">{s.volume}</td>
                      <td className="small muted">{s.context ? <>{s.context.environment} · {s.context.version}{s.context.depends_on.length ? <><br />depends on {s.context.depends_on.join(", ")}</> : null}</> : "-"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="grid g2">
              <div className="card">
                <h2>Root-cause graph</h2>
                <p className="muted small" style={{ marginTop: -6 }}>Ordered by when each service degraded. Arrow: A spiked before B (lag, correlation).</p>
                <RootCauseGraph snap={snap} />
              </div>
              <div className="card">
                <h2>Why: model explanation</h2>
                {p && p.risk_level !== "LOW" && p.top_features.some(f => f.contribution > 0.05) ? (
                  <>
                    <p className="muted small" style={{ marginTop: -6 }}>Features pushing risk up (SHAP, log-odds)</p>
                    {p.top_features.filter(f => f.contribution > 0.05).slice(0, 5).map(f => {
                      const mx = p.top_features[0].contribution || 1;
                      return (
                        <div key={f.feature} style={{ marginBottom: 8 }}>
                          <div className="small" style={{ display: "flex", justifyContent: "space-between" }}><span>{prettyFeature(f.feature)}</span><b>+{f.contribution.toFixed(2)}</b></div>
                          <div className="bar-track"><div className="bar-fill" style={{ width: `${(f.contribution / mx) * 100}%`, background: "#004975" }} /></div>
                        </div>
                      );
                    })}
                    {p.risk >= 0.3 && p.counterfactuals.length > 0 && (
                      <p className="small" style={{ marginTop: 12 }}>Counterfactual: if <b>{p.counterfactuals[0].service}</b> were back to baseline, risk would be <b>{(p.counterfactuals[0].risk_if_normal * 100).toFixed(0)}%</b> instead of {(p.risk * 100).toFixed(0)}%.</p>
                    )}
                  </>
                ) : <p className="muted">{!p ? "Explanations come from the evidence lines below." : p.risk_level === "LOW" ? "Risk is low; nothing is pushing it up." : "No feature attribution available for this window."}</p>}
              </div>
            </div>
            {snap.event_timeline !== undefined && (
              <div className="card">
                <h2>Event timeline</h2>
                <p className="muted small" style={{ marginTop: -6 }}>Correlated events across services in the last {snap.scenario === "bgl" ? "60" : "45"} minutes, oldest first.</p>
                {snap.event_timeline.length === 0 ? <p className="muted">No correlated incident events right now.</p> : (
                  <table>
                    <thead><tr><th>Time</th><th>Service</th><th>Event</th><th>Detail</th></tr></thead>
                    <tbody>
                      {snap.event_timeline.map((e, i) => (
                        <tr key={i}>
                          <td className="mono small">{e.ts.slice(11, 19)}</td><td>{e.service}</td>
                          <td>{e.kind === "root cause identified" || e.kind === "risk HIGH" ? <b>{e.kind}</b> : e.kind}</td>
                          <td className="small muted">{e.detail}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}
            <div className="card">
              <h2>Evidence</h2>
              {[...snap.evidence, ...snap.instance_anomalies.slice(-2).flatMap(a => a.evidence)].length === 0 && <p className="muted">No supporting log lines in this window.</p>}
              {[...snap.evidence, ...snap.instance_anomalies.slice(-2).flatMap(a => a.evidence)].slice(0, 8).map((e, i) => (
                <div key={i} className={`ev ${e.level}`}>
                  <div className="meta">line {e.line_id} · {e.ts.slice(0, 19)} · {e.service} · {e.level}</div>
                  <div className="mono">{e.message}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid" style={{ alignContent: "start" }}>
            <div className="card">
              <h2>Recommended action</h2>
              {snap.recommendation ? (
                <>
                  <p style={{ marginTop: 0 }}>Target <b>{snap.recommendation.service}</b> ({snap.recommendation.symptom})</p>
                  <ol style={{ paddingLeft: 18, margin: "0 0 12px" }}>{snap.recommendation.actions.map(a => <li key={a} style={{ marginBottom: 4 }}>{a}</li>)}</ol>
                  <div className="small muted">Confidence {snap.recommendation.confidence.toFixed(2)} · expected recovery ~{snap.recommendation.expected_recovery_min} min</div>
                  {snap.recommendation.impact && <p className="small" style={{ margin: "8px 0 0" }}><b>Impact:</b> {snap.recommendation.impact.summary}.</p>}
                </>
              ) : <p className="muted">No action needed at this time.</p>}
            </div>
            <div className="card">
              <h2>Ask the Advisor</h2>
              <div className="chips">{QUESTIONS.map(x => <button key={x} className="ghost" onClick={() => ask(x)} disabled={asking}>{x}</button>)}</div>
              <div className="chat">
                {msgs.length === 0 && <p className="muted small">Answers are grounded in the agents&apos; outputs at the selected time and cite log line ids.</p>}
                {msgs.map((m, i) => (
                  <div key={i} className={`msg ${m.who}`}>
                    <div className="who">{m.who === "user" ? "You" : "Advisor"}{m.meta ? ` · ${m.meta}` : ""}</div>{m.text}
                  </div>
                ))}
                {asking && <div className="msg bot muted">Thinking...</div>}
                <div ref={chatEnd} />
              </div>
              <form onSubmit={e => { e.preventDefault(); ask(q); }} style={{ display: "flex", gap: 8 }}>
                <input type="text" value={q} onChange={e => setQ(e.target.value)} placeholder="Ask about the logs..." style={{ flex: 1 }} aria-label="Question" />
                <button type="submit" disabled={asking || !q.trim()}>Ask</button>
              </form>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

function InstanceTable({ snap }: { snap: Snapshot }) {
  if (!snap.instance_anomalies.length) return <p className="muted">No slow instances up to this time. Use &quot;Jump to&quot; to move to a flagged VM.</p>;
  return (
    <table>
      <thead><tr><th>Instance</th><th>Finished</th><th>Why flagged</th><th>Injected fault?</th></tr></thead>
      <tbody>{snap.instance_anomalies.map(a => (
        <tr key={a.instance}><td className="mono">{a.instance.slice(0, 8)}</td><td className="mono">{a.t1.slice(11, 19)}</td><td>{a.reason}</td>
          <td>{a.labelled_fault ? "Yes" : <span className="muted">No (false alarm)</span>}</td></tr>
      ))}</tbody>
    </table>
  );
}
