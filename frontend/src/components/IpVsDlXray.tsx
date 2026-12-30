import React, { useMemo, useState } from "react";
import { HealthResponse, PipelineMode, XRayArtifact } from "../types/circuit";

export interface IpVsDlXrayProps {
  xrayArtifacts: XRayArtifact[];
  timingsMs: Record<string, number>;
  pipelineMode: PipelineMode;
  health: HealthResponse | null;
}

const TIMING_COLORS: Record<string, string> = {
  preprocess: "#64748b",
  wire: "#2563eb",
  detect: "#7c3aed",
  topology: "#16a34a",
  ocr: "#0891b2",
  associate: "#d97706",
  layout: "#475569",
  erc: "#dc2626",
};

interface OcrMetaEntry {
  raw_text: string;
  confidence: number;
  matched_component_id: string | null;
  matched_refdes: string | null;
}

export const IpVsDlXray: React.FC<IpVsDlXrayProps> = ({
  xrayArtifacts,
  timingsMs,
  pipelineMode,
  health,
}) => {
  const [topoView, setTopoView] = useState<
    "topology_graph" | "wire_cc_color" | "suppressed_wire_mask"
  >("topology_graph");

  const byName = useMemo(
    () => new Map(xrayArtifacts.map((a) => [a.name, a])),
    [xrayArtifacts]
  );

  if (xrayArtifacts.length === 0) {
    return (
      <div className="scroll-pane" style={{ color: "var(--chrome-muted)" }}>
        Parse a hand-drawn sketch or sample circuit to inspect all 5 IPPR &amp; DL X-Ray stages.
      </div>
    );
  }

  const normRgb = byName.get("normalized_rgb");
  const normGray = byName.get("normalized_gray");

  const wireArtifacts = xrayArtifacts.filter((a) => a.stage === "wire");
  const unetMask =
    byName.get("unet_binary") ??
    byName.get("unet_comparison_binary") ??
    wireArtifacts.find((a) => a.metadata?.wire_mode === "unet");
  const ipMask =
    byName.get("morphed") ??
    byName.get("ip_comparison_binary") ??
    wireArtifacts.find((a) => a.metadata?.wire_mode === "ip");

  const detArt = byName.get("detections_ports");
  const detList = Array.isArray(detArt?.metadata?.detections)
    ? (detArt!.metadata.detections as { type: string }[])
    : [];
  const classCounts = detList.reduce<Record<string, number>>((acc, d) => {
    acc[d.type] = (acc[d.type] ?? 0) + 1;
    return acc;
  }, {});

  const topoGraphArt = byName.get("topology_graph");
  const activeTopoArt = byName.get(topoView) ?? topoGraphArt ?? byName.get("wire_cc_color");
  const topoStats = (topoGraphArt?.metadata ?? {}) as Record<string, unknown>;

  const ocrArt = byName.get("ocr_association");
  const ocrList = Array.isArray(ocrArt?.metadata?.ocr_detections)
    ? (ocrArt!.metadata.ocr_detections as OcrMetaEntry[])
    : [];

  const stageKeys = ["preprocess", "wire", "detect", "topology", "ocr", "associate", "layout", "erc"];
  const totalMs = stageKeys.reduce((sum, k) => sum + (timingsMs[k] ?? 0), 0);
  const activeProvider = health?.onnx_providers[0] ?? "CPUExecutionProvider";

  const fmtRatio = (art?: XRayArtifact) => {
    const r = art?.metadata?.fg_ratio;
    return typeof r === "number" ? `${(r * 100).toFixed(2)}% fg` : "";
  };

  return (
    <div className="scroll-pane">
      {/* Latency Breakdown & Hardware Summary */}
      <div className="xray-card">
        <div className="xray-card-header">
          <strong>5-Stage IPPR &amp; Deep Learning Telemetry</strong>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <span className={`lt-brand-badge ${activeProvider.includes("CUDA") ? "gpu" : ""}`}>
              {activeProvider}
            </span>
            {health?.manifest_version && (
              <span className="lt-brand-badge">{health.manifest_version}</span>
            )}
            <span className="lt-brand-badge">Total: {totalMs.toFixed(1)} ms</span>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            height: 12,
            borderRadius: 3,
            overflow: "hidden",
            background: "#e2e8f0",
          }}
        >
          {stageKeys.map((key) => {
            const ms = timingsMs[key] ?? 0;
            const pct = totalMs > 0 ? (ms / totalMs) * 100 : 0;
            if (pct <= 0) return null;
            return (
              <div
                key={key}
                title={`${key}: ${ms.toFixed(1)} ms`}
                style={{
                  width: `${Math.max(pct, 2)}%`,
                  background: TIMING_COLORS[key] ?? "#64748b",
                }}
              />
            );
          })}
        </div>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 10,
            marginTop: 6,
            fontFamily: "var(--font-mono)",
            fontSize: 11,
          }}
        >
          {stageKeys.map((key) =>
            timingsMs[key] !== undefined ? (
              <span key={key} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <span
                  style={{
                    width: 8,
                    height: 8,
                    borderRadius: 2,
                    background: TIMING_COLORS[key] ?? "#64748b",
                  }}
                />
                {key}: {timingsMs[key].toFixed(1)}ms
              </span>
            ) : null
          )}
        </div>
      </div>

      {/* Stage 1 */}
      <div className="xray-card">
        <div className="xray-card-header">
          <strong>Stage 1 — Classical IP Prep (EXIF &amp; Aspect-Preserving Normalization)</strong>
          <span className="lt-tag">IP · {(timingsMs.preprocess ?? 0).toFixed(1)} ms</span>
        </div>
        <div className="xray-grid-2">
          {normRgb && (
            <div className="xray-img-box">
              <img src={`data:image/png;base64,${normRgb.image_b64}`} alt="Normalized RGB" />
              <div className="xray-img-caption">
                <span>normalized_rgb</span>
                <span>
                  {normRgb.width}×{normRgb.height}
                </span>
              </div>
            </div>
          )}
          {normGray && (
            <div className="xray-img-box">
              <img src={`data:image/png;base64,${normGray.image_b64}`} alt="Normalized Gray" />
              <div className="xray-img-caption">
                <span>normalized_gray</span>
                <span>
                  {normGray.width}×{normGray.height}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Stage 2 */}
      <div className="xray-card">
        <div className="xray-card-header">
          <strong>Stage 2 — Wire Extraction: Classical IP vs U-Net++ Tiled Segmentation</strong>
          <span className="lt-tag">
            Active: {pipelineMode === "dl_hybrid" ? "U-Net++ (DL)" : "Classical IP"} ·{" "}
            {(timingsMs.wire ?? 0).toFixed(1)} ms
          </span>
        </div>
        <div className="xray-grid-2">
          {ipMask && (
            <div className="xray-img-box">
              <img src={`data:image/png;base64,${ipMask.image_b64}`} alt="Classical IP Wire Mask" />
              <div className="xray-img-caption">
                <span>
                  Classical IP (NLM+CLAHE+Morph){" "}
                  {pipelineMode === "ip_baseline" ? "[ACTIVE]" : "[CMP]"}
                </span>
                <span>{fmtRatio(ipMask)}</span>
              </div>
            </div>
          )}
          {unetMask && (
            <div className="xray-img-box">
              <img src={`data:image/png;base64,${unetMask.image_b64}`} alt="U-Net++ Wire Mask" />
              <div className="xray-img-caption">
                <span>
                  U-Net++ 256px Tiled {pipelineMode === "dl_hybrid" ? "[ACTIVE]" : "[CMP]"}
                </span>
                <span>{fmtRatio(unetMask)}</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Stage 3 */}
      <div className="xray-card">
        <div className="xray-card-header">
          <strong>Stage 3 — YOLO26s-Pose Detection &amp; Port Refinement</strong>
          <span className="lt-tag">DL · {(timingsMs.detect ?? 0).toFixed(1)} ms</span>
        </div>
        {detArt && (
          <div className="xray-img-box">
            <img src={`data:image/png;base64,${detArt.image_b64}`} alt="YOLO26s-Pose Detections" />
            <div className="xray-img-caption">
              <span>detections_ports</span>
              <span>
                {Object.entries(classCounts)
                  .map(([k, v]) => `${k}:${v}`)
                  .join(" · ") || "0 detections"}
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Stage 4 */}
      <div className="xray-card">
        <div className="xray-card-header">
          <strong>Stage 4 — Wire CC-Guided Graph &amp; 180° Crossover</strong>
          <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
            {(
              [
                ["topology_graph", "Graph"],
                ["wire_cc_color", "Wire CCs"],
                ["suppressed_wire_mask", "Suppressed"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`lt-btn ${topoView === key ? "active" : ""}`}
                style={{ height: 22, fontSize: 11 }}
                onClick={() => setTopoView(key)}
              >
                {label}
              </button>
            ))}
            <span className="lt-tag">PR · {(timingsMs.topology ?? 0).toFixed(1)} ms</span>
          </div>
        </div>
        {activeTopoArt && (
          <div className="xray-img-box">
            <img src={`data:image/png;base64,${activeTopoArt.image_b64}`} alt={activeTopoArt.name} />
            <div className="xray-img-caption">
              <span>{activeTopoArt.name}</span>
              <span>
                nets:{String(topoStats.net_count ?? "—")} · comps:
                {String(topoStats.component_count ?? "—")} · xover:
                {String(topoStats.crossover_count ?? 0)} · junc:
                {String(topoStats.junction_count ?? 0)} · mode:
                {String(topoStats.crossing_mode ?? "180deg")}
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Stage 5 */}
      <div className="xray-card">
        <div className="xray-card-header">
          <strong>Stage 5 — PARSeq OCR &amp; 3-Constraint Hungarian Match</strong>
          <span className="lt-tag">
            DL+PR · {((timingsMs.ocr ?? 0) + (timingsMs.associate ?? 0)).toFixed(1)} ms
          </span>
        </div>
        {ocrArt && (
          <div className="xray-img-box" style={{ marginBottom: 8 }}>
            <img src={`data:image/png;base64,${ocrArt.image_b64}`} alt="OCR Association" />
            <div className="xray-img-caption">
              <span>ocr_association</span>
              <span>{ocrList.length} recognized text regions</span>
            </div>
          </div>
        )}
        {ocrList.length > 0 && (
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              fontFamily: "var(--font-mono)",
              fontSize: 11,
            }}
          >
            <thead>
              <tr style={{ background: "#f1f5f9", textAlign: "left" }}>
                <th style={{ padding: "4px 8px" }}>OCR Text</th>
                <th style={{ padding: "4px 8px" }}>Confidence</th>
                <th style={{ padding: "4px 8px" }}>Assigned Target</th>
              </tr>
            </thead>
            <tbody>
              {ocrList.map((entry, idx) => (
                <tr key={idx} style={{ borderTop: "1px solid #e2e8f0" }}>
                  <td style={{ padding: "4px 8px", fontWeight: 600 }}>{entry.raw_text}</td>
                  <td style={{ padding: "4px 8px" }}>{(entry.confidence * 100).toFixed(1)}%</td>
                  <td
                    style={{
                      padding: "4px 8px",
                      color: entry.matched_refdes ? "#15803d" : "#b45309",
                    }}
                  >
                    {entry.matched_refdes ?? "Unresolved"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
