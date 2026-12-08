const AGENTS = [
  ["1", "Parser", "Normalises raw lines into one event schema: time, service, level, template, message, latency, status. Regex template mining for full files; Loghub structured CSVs when available."],
  ["2", "Detector", "Per service and minute: robust z-scores against a rolling 2-hour baseline (error rate, p95 latency, 5xx, rare templates), confirmed in 2 of 3 windows. Per dataset: LightGBM (HDFS, BGL) and a timing detector (OpenStack instances)."],
  ["3", "Correlator", "Finds the service that degraded first: onset of each service's sustained rise plus lagged cross-correlation edges (A spikes, then B). Ranks root causes with a confidence."],
  ["4", "Predictor", "LightGBM on per-service signals, 5/15-minute means and 10-minute trends. Calibrated risk of failure within the horizon, time to failure, SHAP contributions and per-service counterfactuals."],
  ["5", "Advisor", "Answers questions using five tools over the other agents' outputs and cites log line ids. Claude (tool use) when an API key is set; a deterministic offline mode otherwise. Runbook maps service and symptom to actions and recovery time."],
];

export default function Architecture() {
  return (
    <>
      <h1>Architecture</h1>
      <p className="sub">Five agents in sequence, one shared data contract, one API.</p>
      <div className="grid" style={{ gridTemplateColumns: "repeat(5, minmax(0,1fr))", gap: 0 }}>
        {AGENTS.map(([n, name, text], i) => (
          <div key={n} className="card" style={{ borderLeft: i ? "none" : undefined, borderTop: `4px solid ${["#E20015", "#9E2896", "#004975", "#007BC0", "#18837E"][i]}` }}>
            <div className="muted small">Agent {n}</div>
            <h2 style={{ margin: "4px 0 8px" }}>{name}</h2>
            <p className="small" style={{ margin: 0, color: "var(--ink-2)" }}>{text}</p>
          </div>
        ))}
      </div>
      <div className="grid g2 section">
        <div className="card">
          <h2>Data contract</h2>
          <pre className="mono" style={{ margin: 0, whiteSpace: "pre-wrap" }}>{`events      line_id, ts, service, level, template_id, template, message, latency, status
windows     (minute, service) -> volume, warn, error, error_rate, lat_mean, lat_p95, 5xx, new/rare templates
snapshot    { anomaly_score, services[], correlation{root_cause, confidence, ranking, edges},
              prediction{risk, risk_level, time_to_failure_min, top_features, counterfactuals},
              evidence[], recommendation{actions, expected_recovery_min, confidence} }`}</pre>
        </div>
        <div className="card">
          <h2>Datasets</h2>
          <table>
            <thead><tr><th>Dataset</th><th>Size</th><th>Used for</th></tr></thead>
            <tbody>
              <tr><td>HDFS_v1 (Loghub)</td><td>11.2M lines, 575K blocks</td><td>Anomaly detection benchmark</td></tr>
              <tr><td>BGL (Loghub)</td><td>4.7M lines, 214 days</td><td>Alert detection and prediction over time</td></tr>
              <tr><td>OpenStack (Loghub)</td><td>208K lines, 4 injected faults</td><td>Instance anomalies, service monitoring</td></tr>
              <tr><td>Synthetic cascades</td><td>6 + 1 simulated days</td><td>Root cause and outage prediction (labelled)</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div className="card section">
        <h2>Stack</h2>
        <p className="small" style={{ margin: 0 }}>Python 3, pandas, scikit-learn, LightGBM, XGBoost, PyTorch (BiLSTM, GRU, DeepLog, autoencoder), FastAPI. Dashboard in Next.js. Both packaged with Docker Compose.</p>
      </div>
    </>
  );
}
