"use client";
import { useEffect, useState } from "react";
import { get } from "@/lib/api";

type R = { precision: number; recall: number; f1: number; pr_auc: number; roc_auc?: number; tp?: number; fp?: number; fn?: number; positives?: number; n?: number };
type Any = any; // eslint-disable-line

const NAMES: Record<string, string> = {
  lightgbm: "LightGBM", xgboost: "XGBoost", bilstm_attention: "BiLSTM + attention + event counts", deeplog: "DeepLog (unsupervised)",
  logistic: "Logistic regression (baseline)", gru: "GRU (multi-task)", robust_z: "Robust z-score on timings",
  isolation_forest: "Isolation Forest", autoencoder: "Autoencoder",
};
const pct = (v?: number | null) => (v == null ? "-" : v.toFixed(3));
const pc = (v?: number | null) => (v == null ? "-" : `${Math.round(v * 100)}%`);

function Bars({ rows, metric, selected }: { rows: [string, R][]; metric: keyof R; selected?: string }) {
  const max = Math.max(...rows.map(([, r]) => Number(r[metric] ?? 0)), 1e-9);
  return (
    <div>
      {rows.map(([k, r]) => {
        const v = Number(r[metric] ?? 0);
        return (
          <div key={k} style={{ display: "grid", gridTemplateColumns: "190px 1fr 56px", gap: 10, alignItems: "center", marginBottom: 8 }}>
            <span className="small" style={{ fontWeight: k === selected ? 700 : 400 }}>{NAMES[k] || k}{k === selected ? " (deployed)" : ""}</span>
            <div className="bar-track" style={{ height: 14 }}>
              <div className="bar-fill" style={{ width: `${(v / max) * 100}%`, background: k === selected ? "#007BC0" : "#C1C7CC" }} />
            </div>
            <b className="small" style={{ textAlign: "right" }}>{v.toFixed(3)}</b>
          </div>
        );
      })}
    </div>
  );
}

function ModelTable({ rows, selected, extra }: { rows: [string, R][]; selected?: string; extra?: (k: string) => React.ReactNode }) {
  return (
    <table>
      <thead><tr><th>Model</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th><th className="num">PR-AUC</th>{extra && <th>Notes</th>}</tr></thead>
      <tbody>{rows.map(([k, r]) => (
        <tr key={k} style={{ fontWeight: k === selected ? 700 : 400 }}>
          <td>{NAMES[k] || k}{k === selected ? " (deployed)" : ""}</td>
          <td className="num">{pct(r.precision)}</td><td className="num">{pct(r.recall)}</td><td className="num">{pct(r.f1)}</td><td className="num">{pct(r.pr_auc)}</td>
          {extra && <td className="small">{extra(k)}</td>}
        </tr>))}
      </tbody>
    </table>
  );
}

export default function Models() {
  const [m, setM] = useState<Any>(null);
  const [err, setErr] = useState("");
  useEffect(() => { get<Any>("/metrics").then(setM).catch(e => setErr(String(e))); }, []);
  if (err) return <p className="err">{err}</p>;
  if (!m) return <p className="muted">Loading metrics...</p>;
  const h = m.hdfs, b = m.bgl, o = m.openstack, s = m.synthetic, a = m.advisor?.modes?.offline, ac = m.advisor?.modes?.claude;
  const hRows = (split: string): [string, R][] => Object.entries(h?.splits?.[split] || {}).filter(([k]) => !k.startsWith("_")).map(([k, v]: Any) => [k, v.test]);
  const bRows: [string, R][] = b ? Object.entries(b.models).map(([k, v]: Any) => [k, v.test]) : [];
  return (
    <>
      <h1>Models &amp; metrics</h1>
      <p className="sub">Every number is on held-out test data. Thresholds were tuned on validation data only, and each deep model is shown next to its baseline.</p>

      {h && (
        <section className="section">
          <h2>HDFS_v1: anomaly detection per block</h2>
          <p className="muted" style={{ marginTop: -6 }}>{h.blocks.toLocaleString()} blocks, {h.anomalies.toLocaleString()} anomalous ({(100 * h.anomalies / h.blocks).toFixed(1)}%). Features: event counts and event bigrams per block; sequence models read the event sequence.</p>
          <div className="grid g4" style={{ marginBottom: 16 }}>
            {(() => { const r = h.splits.chronological[h.selected].test; return (<>
              <div className="card kpi"><div className="label">F1 (time-ordered split)</div><div className="value">{r.f1.toFixed(3)}</div><div className="note">{NAMES[h.selected]}</div></div>
              <div className="card kpi"><div className="label">Precision / recall</div><div className="value">{r.precision.toFixed(3)} / {r.recall.toFixed(3)}</div><div className="note">{r.tp} found, {r.fp} false alarms, {r.fn} missed</div></div>
              <div className="card kpi"><div className="label">PR-AUC</div><div className="value">{r.pr_auc.toFixed(4)}</div><div className="note">Positives in test: {r.positives}</div></div>
              <div className="card kpi"><div className="label">F1 (random split)</div><div className="value">{h.splits.random[h.selected].test.f1.toFixed(3)}</div><div className="note">For comparison with published results</div></div>
            </>); })()}
          </div>
          <div className="grid g2">
            <div className="card"><h3>Time-ordered split (train on the past, test on the future)</h3><ModelTable rows={hRows("chronological")} selected={h.selected} />
              <div className="note-box small" style={{ marginTop: 12 }}>Drift check: events whose share among normal blocks moved by more than {h.splits.chronological._drift?.threshold} between training and validation are dropped ({(h.splits.chronological._drift?.dropped_events || []).join(", ") || "none"}). Late HDFS blocks lose the &quot;Served block&quot; and &quot;Deleting block&quot; steps because the log ends; without this, F1 on the future falls below 0.1.</div></div>
            <div className="card"><h3>F1 on the time-ordered split</h3><Bars rows={hRows("chronological")} metric="f1" selected={h.selected} />
              <h3 style={{ marginTop: 16 }}>F1 on the random split</h3><Bars rows={hRows("random")} metric="f1" selected={h.selected} /></div>
          </div>
        </section>
      )}

      {b && (
        <section className="section" style={{ marginTop: 32 }}>
          <h2>BGL: alert detection and 30-minute prediction</h2>
          <p className="muted" style={{ marginTop: -6 }}>{b.windows.toLocaleString()} five-minute windows over 214 days. Train / validation / test split by time ({b.split.train_end.slice(0, 10)} / {b.split.val_end.slice(0, 10)}). The alert label is only a target, never an input.</p>
          <div className="grid g4" style={{ marginBottom: 16 }}>
            <div className="card kpi"><div className="label">Detection F1 (this window)</div><div className="value">{b.detection.test.f1.toFixed(3)}</div><div className="note">PR-AUC {b.detection.test.pr_auc.toFixed(3)}, precision {b.detection.test.precision.toFixed(2)}, recall {b.detection.test.recall.toFixed(2)}</div></div>
            <div className="card kpi"><div className="label">Prediction PR-AUC (30 min)</div><div className="value">{b.models[b.selected].test.pr_auc.toFixed(3)}</div><div className="note">Base rate {(100 * b.models[b.selected].test.positives / b.models[b.selected].test.n).toFixed(1)}% - {(b.models[b.selected].test.pr_auc / (b.models[b.selected].test.positives / b.models[b.selected].test.n)).toFixed(1)}x better than chance</div></div>
            <div className="card kpi"><div className="label">Alert episodes warned</div><div className="value">{b.models[b.selected].lead.warned}/{b.models[b.selected].lead.episodes}</div><div className="note">Alarm in the 30 min before onset, median lead {b.models[b.selected].lead.median_lead_min} min</div></div>
            <div className="card kpi"><div className="label">Time-to-failure MAE</div><div className="value">{b.time_to_failure.mae_min} min</div><div className="note">vs {b.time_to_failure.baseline_mae_min} min for a constant guess (alert within 2 h)</div></div>
          </div>
          <div className="grid g2">
            <div className="card"><h3>Prediction models (alert in the next 30 minutes)</h3>
              <ModelTable rows={bRows} selected={b.selected} extra={k => `warned ${b.models[k].lead.warned}/${b.models[k].lead.episodes} episodes`} /></div>
            <div className="card"><h3>PR-AUC by model</h3><Bars rows={bRows} metric="pr_auc" selected={b.selected} />
              <div className="note-box small" style={{ marginTop: 12 }}>Detection reads the words of every line (a text model trained on the first 60% of the log), so it still works on message types that first appear after training: 80% of test lines use a message type never seen in training.{b.detection.candidates && <> Window-count model without the text scores: F1 {b.detection.candidates.lightgbm.f1.toFixed(3)}; selected on validation: {b.detection.model === "max_line_score" ? "text model" : "LightGBM"}.</>} Prediction is hard: fewer than 7% of alert bursts have any warning-level line in the 30 minutes before, and 77% of windows contain no log lines. These numbers say so.</div></div>
          </div>
        </section>
      )}

      {o && (
        <section className="section" style={{ marginTop: 32 }}>
          <h2>OpenStack: anomalous VM instances</h2>
          <p className="muted" style={{ marginTop: -6 }}>Trained on {o.train}; alarm threshold set on {o.threshold_set_on}; tested on the {o.test}.</p>
          <div className="grid g2">
            <div className="card"><ModelTable rows={Object.entries(o.models).map(([k, v]: Any) => [k, v])} selected={o.selected}
              extra={k => `faults ranked ${o.models[k].bad_ranks.join(", ")} of 198`} /></div>
            <div className="card"><div className="note-box small">{o.caveat} The injected faults are slow VM spawns (31-51 s against a normal 20 s); timing features catch all four. The deployed detector was chosen before looking at test results.</div></div>
          </div>
        </section>
      )}

      {s && (
        <section className="section" style={{ marginTop: 32 }}>
          <h2>Multi-service cascades: correlation and prediction</h2>
          <p className="muted" style={{ marginTop: -6 }}>{s.note} The real logs contain no labelled multi-service failures, so root-cause ranking and outage prediction are validated here. {s.test_incidents} held-out incidents.</p>
          <div className="grid g4">
            <div className="card kpi"><div className="label">Detection lead time</div><div className="value">{s.detection.median_lead_min} min</div><div className="note">{s.detection.incidents_detected}/{s.test_incidents} detected before outage · {s.detection.false_alarm_episodes_per_day} false alarms/day</div></div>
            <div className="card kpi"><div className="label">Root cause correct</div><div className="value">{s.root_cause.top1}/{s.root_cause.of}</div><div className="note">top-3: {s.root_cause.top3}/{s.root_cause.of}</div></div>
            <div className="card kpi"><div className="label">Outage prediction (15 min)</div><div className="value">F1 {s.prediction.f1.toFixed(2)}</div><div className="note">PR-AUC {s.prediction.pr_auc.toFixed(3)} · warned {s.prediction_lead.incidents_warned}/{s.test_incidents}</div></div>
            <div className="card kpi"><div className="label">Time-to-failure MAE</div><div className="value">{s.prediction.ttf_mae_min} min</div><div className="note">On windows within 15 min of an outage</div></div>
          </div>
        </section>
      )}

      {a && (
        <section className="section" style={{ marginTop: 32 }}>
          <h2>Advisor: are the answers right and grounded?</h2>
          <p className="muted" style={{ marginTop: -6 }}>Fresh simulated set ({a.incidents} incidents, never used for training or tuning). The whole agent graph runs; 5 minutes before each outage the Advisor gets 10 questions (5 kinds, 2 phrasings each), plus {a.quiet_questions} questions at quiet times. Scored automatically against the simulator&apos;s labels and the agents&apos; data.</p>
          <div className="grid g4" style={{ marginBottom: 16 }}>
            <div className="card kpi"><div className="label">Root cause named correctly</div><div className="value">{pc(a.root_cause_correct)}</div><div className="note">why, root-cause and action questions</div></div>
            <div className="card kpi"><div className="label">Citations valid</div><div className="value">{pc(a.citation_precision)}</div><div className="note">{a.citations} cited log lines: exist, anomalous service, last 10 min</div></div>
            <div className="card kpi"><div className="label">Correct runbook action</div><div className="value">{pc(a.action_correct)}</div><div className="note">with confidence and recovery time: {pc(a.confidence_and_recovery)}</div></div>
            <div className="card kpi"><div className="label">False alarms at quiet times</div><div className="value">{pc(a.quiet_false_alarm_rate)}</div><div className="note">{a.hallucinated_service_names} invented service names</div></div>
          </div>
          <div className="grid g2">
            <div className="card"><h3>Example answer</h3>
              {a.examples?.slice(0, 2).map((e: Any) => (
                <div key={e.question} style={{ marginBottom: 12 }}><div className="small muted">{e.question} (true root: {e.true_root})</div><div className="small">{e.answer}</div></div>))}
            </div>
            <div className="card"><h3>Scope</h3>
              <div className="note-box small">These scores are for the offline Advisor, which writes answers directly from the agents&apos; data, so they mostly confirm the agents are right and the answer is wired to them.{ac ? ` Claude mode: root cause ${pc(ac.root_cause_correct)}, citations valid ${pc(ac.citation_precision)}, actions ${pc(ac.action_correct)}.` : " The Claude mode is scored by the same script (python train/eval_advisor.py --claude) when an API key is set; it has not been run yet."}</div>
            </div>
          </div>
        </section>
      )}
    </>
  );
}
