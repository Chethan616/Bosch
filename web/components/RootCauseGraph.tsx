"use client";
import type { Snapshot } from "@/lib/api";

/** Services laid out left-to-right by when they started degrading. Arrows point from the
 *  earlier service to the later one (lagged correlation); the root cause is filled red. */
export default function RootCauseGraph({ snap }: { snap: Snapshot }) {
  const c = snap.correlation;
  if (!c.root_cause) return <p className="muted">No correlated anomalies at this time.</p>;
  const ranked = [...c.ranking].sort((a, b) => a.first_spike.localeCompare(b.first_spike));
  const order = ranked.map(r => r.service);
  const first = Object.fromEntries(ranked.map(r => [r.service, r.first_spike]));
  // keep one edge per pair, in the direction of time (earlier -> later)
  const pos = Object.fromEntries(order.map((s, i) => [s, i]));
  const edges = c.edges.filter(e => e.src in pos && e.dst in pos && pos[e.src] < pos[e.dst])
    .sort((a, b) => b.corr - a.corr);
  const W = 560, nodeW = 124, nodeH = 44, gap = order.length > 1 ? (W - nodeW - 8) / (order.length - 1) : 0;
  const H = 70 + Math.min(edges.length, 6) * 12 + 20;
  const cx = (s: string) => 4 + pos[s] * gap + nodeW / 2;
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Root cause graph">
        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="#43464A" />
          </marker>
        </defs>
        {edges.slice(0, 6).map((e, i) => {
          const x1 = cx(e.src), x2 = cx(e.dst), y = nodeH + 8, depth = 14 + i * 12;
          return (
            <path key={i} d={`M${x1},${y} C${x1},${y + depth} ${x2},${y + depth} ${x2},${y + 2}`} fill="none"
              stroke="#43464A" strokeWidth={1 + e.corr} opacity={0.75} markerEnd="url(#arr)">
              <title>{`${e.src} -> ${e.dst}: +${e.lag} min, r=${e.corr}`}</title>
            </path>
          );
        })}
        {order.map(s => {
          const x = 4 + pos[s] * gap, isRoot = s === c.root_cause;
          return (
            <g key={s}>
              <rect x={x} y={4} width={nodeW} height={nodeH} fill={isRoot ? "#E20015" : "#fff"} stroke={isRoot ? "#E20015" : "#000"} />
              <text x={x + nodeW / 2} y={22} fontSize={12} fontWeight={700} textAnchor="middle" fill={isRoot ? "#fff" : "#000"}>{s}</text>
              <text x={x + nodeW / 2} y={38} fontSize={10} textAnchor="middle" fill={isRoot ? "#fff" : "#71767C"}>
                {isRoot ? "root cause, " : ""}from {first[s].slice(11, 16)}
              </text>
            </g>
          );
        })}
      </svg>
      {edges.length > 0 && (
        <table className="small" style={{ marginTop: 4 }}>
          <tbody>{edges.slice(0, 3).map((e, i) => (
            <tr key={i}><td>{e.src} &rarr; {e.dst}</td><td className="num">+{e.lag} min</td><td className="num">r = {e.corr.toFixed(2)}</td></tr>
          ))}</tbody>
        </table>
      )}
    </div>
  );
}
