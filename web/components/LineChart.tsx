"use client";
import { useEffect, useMemo, useRef, useState } from "react";

export type Series = { name: string; color: string; values: number[] };
type Band = { start: number; end: number; label: string };

/** Time-series line chart: 2px lines, hairline grid, hover crosshair + tooltip,
 *  optional threshold line, shaded bands (e.g. outages) and a selected-time cursor. */
export default function LineChart({ t, series, height = 220, yMax, threshold, bands = [], cursor, onPick, yFormat = (v: number) => v.toFixed(2), yLabel }:
  { t: string[]; series: Series[]; height?: number; yMax?: number; threshold?: { value: number; label: string };
    bands?: Band[]; cursor?: number; onPick?: (i: number) => void; yFormat?: (v: number) => string; yLabel?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(800);
  const [hover, setHover] = useState<number | null>(null);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(e => setW(e[0].contentRect.width));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  const n = t.length;
  const pad = { l: 44, r: 16, t: 10, b: 26 };
  const iw = Math.max(10, w - pad.l - pad.r), ih = height - pad.t - pad.b;
  const max = yMax ?? Math.max(1e-6, ...series.flatMap(s => s.values));
  const x = (i: number) => pad.l + (n <= 1 ? 0 : (i / (n - 1)) * iw);
  const y = (v: number) => pad.t + ih - (Math.min(v, max) / max) * ih;
  // downsample to ~1 point per pixel (keep the max of each bucket so spikes survive)
  const paths = useMemo(() => series.map(s => {
    const step = Math.max(1, Math.floor(n / iw));
    let d = "";
    for (let i = 0; i < n; i += step) {
      let v = -Infinity, k = i;
      for (let j = i; j < Math.min(n, i + step); j++) if (s.values[j] > v) { v = s.values[j]; k = j; }
      d += `${d ? "L" : "M"}${x(k).toFixed(1)},${y(v ?? 0).toFixed(1)}`;
    }
    return d;
  }), [series, n, iw, max]);  // eslint-disable-line
  const ticks = [0, .25, .5, .75, 1].map(f => f * max);
  const xt = 6;
  const idxFromEvent = (e: React.MouseEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    return Math.round(Math.min(Math.max((e.clientX - r.left - pad.l) / iw, 0), 1) * (n - 1));
  };
  return (
    <div ref={ref} style={{ position: "relative" }}>
      <svg width={w} height={height} role="img" aria-label={yLabel || "time series"}
        onMouseMove={e => setHover(idxFromEvent(e))} onMouseLeave={() => setHover(null)}
        onClick={e => onPick?.(idxFromEvent(e))} style={{ cursor: onPick ? "pointer" : "default", display: "block" }}>
        {bands.map((b, i) => (
          <rect key={i} x={x(b.start)} y={pad.t} width={Math.max(2, x(b.end) - x(b.start))} height={ih} fill="#E20015" opacity={0.08} />
        ))}
        {ticks.map((v, i) => (
          <g key={i}>
            <line x1={pad.l} x2={pad.l + iw} y1={y(v)} y2={y(v)} stroke="#E0E2E5" strokeWidth={1} />
            <text x={pad.l - 6} y={y(v) + 4} fontSize={11} fill="#71767C" textAnchor="end">{yFormat(v)}</text>
          </g>
        ))}
        {Array.from({ length: xt }, (_, k) => Math.round((k / (xt - 1)) * (n - 1))).map(i => (
          <text key={i} x={x(i)} y={height - 8} fontSize={11} fill="#71767C" textAnchor={i === 0 ? "start" : i === n - 1 ? "end" : "middle"}>
            {t[i]?.slice(5, 16).replace("T", " ")}
          </text>
        ))}
        {threshold && (
          <g>
            <line x1={pad.l} x2={pad.l + iw} y1={y(threshold.value)} y2={y(threshold.value)} stroke="#43464A" strokeWidth={1} />
            <text x={pad.l + iw - 4} y={y(threshold.value) - 5} fontSize={11} fill="#43464A" textAnchor="end">{threshold.label}</text>
          </g>
        )}
        {paths.map((d, i) => <path key={i} d={d} fill="none" stroke={series[i].color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />)}
        {cursor !== undefined && cursor >= 0 && (
          <line x1={x(cursor)} x2={x(cursor)} y1={pad.t} y2={pad.t + ih} stroke="#000" strokeWidth={1.5} />
        )}
        {hover !== null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={pad.t + ih} stroke="#71767C" strokeWidth={1} />
            {series.map((s, i) => (
              <circle key={i} cx={x(hover)} cy={y(s.values[hover] ?? 0)} r={4} fill={s.color} stroke="#fff" strokeWidth={2} />
            ))}
          </g>
        )}
      </svg>
      {hover !== null && (
        <div className="tooltip" style={{ left: Math.min(x(hover) + 12, w - 190), top: 8 }}>
          <div style={{ fontWeight: 700, marginBottom: 4 }}>{t[hover]?.replace("T", " ").slice(0, 19)}</div>
          {series.map(s => (
            <div className="row" key={s.name}><span><span className="sw" style={{ background: s.color }} />{s.name}</span><b>{yFormat(s.values[hover] ?? 0)}</b></div>
          ))}
          {onPick && <div className="muted" style={{ marginTop: 4 }}>Click to inspect this time</div>}
        </div>
      )}
    </div>
  );
}
