import React, { useEffect, useMemo, useRef, useState } from "react";
import { AcSweepResult, AcTrace, ProbeTrace } from "../types/circuit";
import { formatEngineeringValue } from "../utils/siUnits";

export const TRACE_PALETTE: readonly string[] = [
  "#22c55e",
  "#00e5ff",
  "#ff4d4f",
  "#facc15",
  "#c084fc",
  "#fb923c",
];

/**
 * Logarithmic-frequency linear interpolation with safe boundary clamping and edge guards.
 */
export function interpolateLogFreq(
  freqs: number[],
  values: number[],
  targetFreq: number
): number | null {
  const n = Math.min(freqs.length, values.length);
  if (n === 0 || !Number.isFinite(targetFreq) || targetFreq <= 0) {
    return null;
  }

  const pts: { f: number; v: number }[] = [];
  for (let i = 0; i < n; i += 1) {
    const f = freqs[i];
    const v = values[i];
    if (Number.isFinite(f) && f > 0 && Number.isFinite(v)) {
      pts.push({ f, v });
    }
  }
  if (pts.length === 0) {
    return null;
  }
  if (pts.length === 1 || targetFreq <= pts[0].f) {
    return pts[0].v;
  }
  if (targetFreq >= pts[pts.length - 1].f) {
    return pts[pts.length - 1].v;
  }

  const logTarget = Math.log10(targetFreq);
  let lo = 0;
  let hi = pts.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].f <= targetFreq) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const f0 = Math.log10(pts[lo].f);
  const f1 = Math.log10(pts[hi].f);
  const span = f1 - f0;
  if (Math.abs(span) < 1e-12) {
    return pts[lo].v;
  }
  const t = (logTarget - f0) / span;
  return pts[lo].v + t * (pts[hi].v - pts[lo].v);
}

export interface BodePlotterProps {
  acSweep: AcSweepResult;
  traces: ProbeTrace[];
  onRemoveTrace: (trace: ProbeTrace) => void;
}

function resolveTraceData(
  acSweep: AcSweepResult,
  trace: ProbeTrace
): AcTrace | undefined {
  return trace.kind === "voltage"
    ? acSweep.node_traces[trace.key]
    : acSweep.branch_traces[trace.key];
}

function formatDecadeTick(hz: number): string {
  if (hz >= 1e9) return `${hz / 1e9}G`;
  if (hz >= 1e6) return `${hz / 1e6}M`;
  if (hz >= 1e3) return `${hz / 1e3}k`;
  if (hz >= 1) return `${hz}`;
  return `${hz.toExponential(0)}`;
}

export const BodePlotter: React.FC<BodePlotterProps> = ({
  acSweep,
  traces,
  onRemoveTrace,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState({ width: 560, height: 420 });
  const [hoverFreq, setHoverFreq] = useState<number | null>(null);

  const validFreqs = useMemo(
    () => acSweep.freq_hz.filter((f) => Number.isFinite(f) && f > 0),
    [acSweep.freq_hz]
  );

  const logMin = useMemo(
    () => (validFreqs.length > 0 ? Math.log10(Math.max(validFreqs[0], 1e-12)) : 0),
    [validFreqs]
  );
  const logMax = useMemo(
    () =>
      validFreqs.length > 1
        ? Math.log10(Math.max(validFreqs[validFreqs.length - 1], 1e-12))
        : logMin + 1,
    [validFreqs, logMin]
  );
  const logSpan = Math.max(logMax - logMin, 1e-6);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") {
      return;
    }
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(260, Math.floor(entry.contentRect.width));
        const h = Math.max(260, Math.floor(entry.contentRect.height));
        setSize({ width: w, height: h });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const padLeft = 58;
  const padRight = 18;
  const padTop = 14;
  const padBottom = 26;
  const gapY = 20;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    canvas.width = Math.floor(size.width * dpr);
    canvas.height = Math.floor(size.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const W = size.width;
    const H = size.height;
    const plotW = Math.max(40, W - padLeft - padRight);
    const usableH = Math.max(80, H - padTop - padBottom - gapY);
    const magH = Math.floor(usableH * 0.55);
    const phaseTop = padTop + magH + gapY;
    const phaseH = usableH - magH;

    // Pure-black LTspice oscilloscope background
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, W, H);

    // Determine Magnitude Y range safely (ignore -360 dB floor spikes unless all floored)
    let magMin = Infinity;
    let magMax = -Infinity;
    for (const tr of traces) {
      const data = resolveTraceData(acSweep, tr);
      if (!data) continue;
      for (const v of data.mag_db) {
        if (Number.isFinite(v) && v > -300) {
          magMin = Math.min(magMin, v);
          magMax = Math.max(magMax, v);
        }
      }
    }
    if (!Number.isFinite(magMin) || !Number.isFinite(magMax)) {
      magMin = -60;
      magMax = 10;
    } else {
      magMin = Math.floor((magMin - 5) / 10) * 10;
      magMax = Math.ceil((magMax + 5) / 10) * 10;
      if (magMax - magMin < 20) {
        magMax = magMin + 20;
      }
    }

    const xOfFreq = (hz: number) => {
      const lf = Math.log10(Math.max(hz, 1e-12));
      return padLeft + ((lf - logMin) / logSpan) * plotW;
    };
    const yOfMag = (db: number) => {
      const clamped = Math.max(magMin, Math.min(magMax, db));
      return padTop + ((magMax - clamped) / (magMax - magMin)) * magH;
    };
    const yOfPhase = (deg: number) => {
      const clamped = Math.max(-180, Math.min(180, deg));
      return phaseTop + ((180 - clamped) / 360) * phaseH;
    };

    // Draw dotted gridlines
    ctx.strokeStyle = "#2d333b";
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);

    // Vertical log decade gridlines
    const decStart = Math.floor(logMin);
    const decEnd = Math.ceil(logMax);
    ctx.font = "11px JetBrains Mono, Consolas, monospace";
    ctx.fillStyle = "#94a3b8";
    for (let dec = decStart; dec <= decEnd; dec += 1) {
      const hz = Math.pow(10, dec);
      const x = xOfFreq(hz);
      if (x >= padLeft - 1 && x <= padLeft + plotW + 1) {
        ctx.beginPath();
        ctx.moveTo(x, padTop);
        ctx.lineTo(x, padTop + magH);
        ctx.moveTo(x, phaseTop);
        ctx.lineTo(x, phaseTop + phaseH);
        ctx.stroke();

        ctx.textAlign = "center";
        ctx.fillText(formatDecadeTick(hz), x, phaseTop + phaseH + 15);
      }
    }

    // Horizontal Magnitude gridlines (5 ticks)
    const magSteps = 4;
    for (let i = 0; i <= magSteps; i += 1) {
      const db = magMin + ((magMax - magMin) * i) / magSteps;
      const y = yOfMag(db);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(`${db.toFixed(0)} dB`, padLeft - 6, y + 3);
    }

    // Horizontal Phase gridlines (-180, -90, 0, +90, +180)
    for (const deg of [-180, -90, 0, 90, 180]) {
      const y = yOfPhase(deg);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(`${deg}°`, padLeft - 6, y + 3);
    }

    // Solid axis frames
    ctx.setLineDash([]);
    ctx.strokeStyle = "#475569";
    ctx.strokeRect(padLeft, padTop, plotW, magH);
    ctx.strokeRect(padLeft, phaseTop, plotW, phaseH);

    // Pane titles
    ctx.textAlign = "left";
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText("Magnitude (dB)", padLeft + 6, padTop + 12);
    ctx.fillText("Phase (deg)", padLeft + 6, phaseTop + 12);

    // Draw traces and -3 dB cutoff markers
    for (const tr of traces) {
      const data = resolveTraceData(acSweep, tr);
      if (!data) continue;
      const count = Math.min(acSweep.freq_hz.length, data.mag_db.length, data.phase_deg.length);

      // Magnitude curve
      ctx.strokeStyle = tr.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < count; i += 1) {
        const f = acSweep.freq_hz[i];
        const db = data.mag_db[i];
        if (!Number.isFinite(f) || f <= 0 || !Number.isFinite(db)) continue;
        const x = xOfFreq(f);
        const y = yOfMag(db);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      // Phase curve (dashed for LTspice clarity)
      ctx.save();
      ctx.strokeStyle = tr.color;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      started = false;
      for (let i = 0; i < count; i += 1) {
        const f = acSweep.freq_hz[i];
        const deg = data.phase_deg[i];
        if (!Number.isFinite(f) || f <= 0 || !Number.isFinite(deg)) continue;
        const x = xOfFreq(f);
        const y = yOfPhase(deg);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();

      // -3 dB cutoff vertical dashed markers
      for (const fc of data.cutoff_hz) {
        if (!Number.isFinite(fc) || fc <= 0) continue;
        const x = xOfFreq(fc);
        if (x < padLeft || x > padLeft + plotW) continue;
        ctx.save();
        ctx.strokeStyle = tr.color;
        ctx.globalAlpha = 0.75;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(x, padTop);
        ctx.lineTo(x, padTop + magH);
        ctx.moveTo(x, phaseTop);
        ctx.lineTo(x, phaseTop + phaseH);
        ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.fillStyle = tr.color;
        ctx.textAlign = x > padLeft + plotW - 95 ? "right" : "left";
        ctx.fillText(
          `fc=${formatEngineeringValue(fc, "Hz")}`,
          x > padLeft + plotW - 95 ? x - 4 : x + 4,
          padTop + 26
        );
        ctx.restore();
      }
    }

    // Synchronized crosshair
    if (hoverFreq !== null && hoverFreq > 0) {
      const cx = xOfFreq(hoverFreq);
      if (cx >= padLeft && cx <= padLeft + plotW) {
        ctx.save();
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(cx, padTop);
        ctx.lineTo(cx, padTop + magH);
        ctx.moveTo(cx, phaseTop);
        ctx.lineTo(cx, phaseTop + phaseH);
        ctx.stroke();
        ctx.restore();
      }
    }
  }, [acSweep, traces, size, logMin, logSpan, hoverFreq]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const plotW = Math.max(40, size.width - padLeft - padRight);
    if (x < padLeft || x > padLeft + plotW) {
      setHoverFreq(null);
      return;
    }
    const frac = (x - padLeft) / plotW;
    const freq = Math.pow(10, logMin + frac * logSpan);
    setHoverFreq(Number.isFinite(freq) && freq > 0 ? freq : null);
  };

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        flex: 1,
        minHeight: 0,
        background: "#000000",
      }}
    >
      {/* Active trace legend pills with auto -3 dB cutoff badges */}
      <div className="trace-pills">
        {traces.length === 0 ? (
          <span style={{ color: "#94a3b8", fontFamily: "var(--font-mono)", fontSize: 11 }}>
            Left-click any wire or component on circuit.asc to plot its Bode trace.
          </span>
        ) : (
          traces.map((tr) => {
            const data = resolveTraceData(acSweep, tr);
            const cutoffs = (data?.cutoff_hz ?? []).filter((f) => Number.isFinite(f) && f > 0);
            return (
              <span
                key={`${tr.kind}-${tr.key}`}
                className="trace-pill"
                style={{ borderColor: tr.color, color: tr.color }}
              >
                <span>{tr.label}</span>
                {cutoffs.length > 0 && (
                  <span style={{ color: "#cbd5e1", fontSize: 10 }}>
                    (fc = {cutoffs.map((f) => formatEngineeringValue(f, "Hz")).join(", ")})
                  </span>
                )}
                <button
                  type="button"
                  data-testid={`remove-trace-${tr.kind}-${tr.key}`}
                  aria-label={`Remove ${tr.label}`}
                  className="trace-pill-remove"
                  style={{
                    background: "transparent",
                    border: "none",
                    color: tr.color,
                    cursor: "pointer",
                    padding: 0,
                  }}
                  onClick={() => onRemoveTrace(tr)}
                >
                  ×
                </button>
              </span>
            );
          })
        )}
      </div>

      {/* Live Crosshair Readout Strip */}
      {hoverFreq !== null && traces.length > 0 && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 12,
            padding: "4px 10px",
            background: "#090d14",
            borderBottom: "1px solid #1e293b",
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: "#e2e8f0",
          }}
        >
          <strong>f = {formatEngineeringValue(hoverFreq, "Hz")}</strong>
          {traces.map((tr) => {
            const data = resolveTraceData(acSweep, tr);
            if (!data) return null;
            const db = interpolateLogFreq(acSweep.freq_hz, data.mag_db, hoverFreq);
            const deg = interpolateLogFreq(acSweep.freq_hz, data.phase_deg, hoverFreq);
            return (
              <span key={`readout-${tr.kind}-${tr.key}`} style={{ color: tr.color }}>
                {tr.label}: {db !== null ? `${db.toFixed(2)} dB` : "—"} /{" "}
                {deg !== null ? `${deg.toFixed(1)}°` : "—"}
              </span>
            );
          })}
        </div>
      )}

      <div ref={containerRef} style={{ flex: 1, minHeight: 260, position: "relative" }}>
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "100%", display: "block", cursor: "crosshair" }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverFreq(null)}
        />
      </div>
    </div>
  );
};
