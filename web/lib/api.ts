export type ServiceContext = { environment: string; version: string; tier: string; team: string; depends_on: string[] };
export type Service = {
  context?: ServiceContext | null;
  service: string; anomaly_score: number; is_anomaly: boolean; z_max: number | null; top_metric: string;
  symptom: string; error_rate: number | null; lat_p95: number | null; error_rate_x: number | null;
  lat_p95_x: number | null; volume: number;
};
export type Evidence = { line_id: number | string; ts: string; service: string; level: string; message: string };
export type Snapshot = {
  agent_trace?: string[];
  event_timeline?: { ts: string; service: string; kind: string; detail: string }[];
  scenario: string; t: string; anomaly_score: number; active_anomalies: number; services: Service[];
  correlation: { root_cause: string | null; confidence: number;
    ranking: { service: string; score: number; first_spike: string; peak_z: number }[];
    edges: { src: string; dst: string; lag: number; corr: number }[]; services: string[] };
  prediction: null | { risk: number; risk_level: "LOW" | "MEDIUM" | "HIGH"; time_to_failure_min: number | null;
    horizon_min: number; top_features: { feature: string; contribution: number; value: number; baseline: number }[];
    counterfactuals: { service: string; risk_if_normal: number }[]; patterns?: string[] };
  evidence: Evidence[];
  recommendation: null | { service: string; symptom: string; actions: string[]; expected_recovery_min: number; confidence: number;
    impact?: { dependents: string[]; degraded_dependents: string[]; other_degraded?: string[]; summary: string } };
  root_cause: string | null; confidence: number;
  instance_anomalies: { instance: string; score: number; t0: string; t1: string; reason: string; labelled_fault: boolean; evidence: Evidence[] }[];
  alerts_in_window?: number;
};
export type ScenarioInfo = { id: string; title: string; description: string; start: string; end: string;
  has_prediction: boolean; bookmarks: { label: string; t: string }[] };
export type Timeline = { t: string[]; services?: Record<string, number[]>; risk?: number[]; n_anomalous?: number[];
  incidents?: { id: number; root: string; precursor: string; start: string; end: string }[];
  alerts?: number[]; volume?: number[]; threshold?: number };

export const STATIC = process.env.NEXT_PUBLIC_STATIC === "1";

export async function get<T>(path: string): Promise<T> {
  if (STATIC) return (await import("./static")).staticGet<T>(path);
  const r = await fetch(`/api${path}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
export async function post<T>(path: string, body: unknown): Promise<T> {
  if (STATIC) return (await import("./static")).staticPost<T>(path, body as { question: string; scenario: string; t: string | null });
  const r = await fetch(`/api${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
export const fmtTime = (s: string) => s.replace("T", " ").slice(0, 16);
export const fmtClock = (s: string) => s.replace("T", " ").slice(11, 16);
