// Static mode (GitHub Pages): the API's answers are pre-exported as JSON files by
// scripts/export_static.py, and the offline Advisor runs in the browser (lib/advisor.ts).
import { answerOffline } from "./advisor";
import type { Snapshot } from "./api";

const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "";
const cache = new Map<string, Promise<unknown>>();

function load<T>(file: string): Promise<T> {
  if (!cache.has(file)) {
    cache.set(file, fetch(`${BASE}/data/${file}`).then(r => {
      if (!r.ok) throw new Error(`${r.status} ${file}`);
      return r.json();
    }));
  }
  return cache.get(file) as Promise<T>;
}

type SnapIndex = { t: string[]; chunk: number };

async function snapshot(name: string, t: string | null): Promise<Snapshot> {
  const idx = await load<SnapIndex>(`snap/${name}/index.json`);
  let i = idx.t.length - 1;
  if (t) {  // last exported time <= t
    let lo = 0, hi = idx.t.length - 1;
    i = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (idx.t[mid] <= t) { i = mid; lo = mid + 1; } else hi = mid - 1;
    }
  }
  const chunk = await load<Snapshot[]>(`snap/${name}/${Math.floor(i / idx.chunk)}.json`);
  return chunk[i % idx.chunk];
}

export async function staticGet<T>(path: string): Promise<T> {
  const [p, q] = path.split("?");
  const t = q ? new URLSearchParams(q).get("t") : null;
  if (p === "/health") return { ok: true, llm: false, static: true } as T;
  if (p === "/scenarios") return load<T>("scenarios.json");
  if (p === "/metrics") return load<T>("metrics.json");
  if (p.startsWith("/timeline/")) return load<T>(`timeline/${p.slice(10)}.json`);
  if (p.startsWith("/snapshot/")) return snapshot(p.slice(10), t) as Promise<T>;
  throw new Error(`not available in the static demo: ${path}`);
}

export async function staticPost<T>(path: string, body: { question: string; scenario: string; t: string | null }): Promise<T> {
  if (path !== "/advisor") throw new Error(`not available in the static demo: ${path}`);
  const snap = await snapshot(body.scenario, body.t);
  const a = answerOffline(body.question, snap);
  return { ...a, mode: "offline", agent_trace: [...(snap.agent_trace || []), "advisor"],
           note: "static demo: offline Advisor in your browser" } as T;
}
