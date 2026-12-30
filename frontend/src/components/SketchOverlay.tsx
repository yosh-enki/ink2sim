import React, { useMemo, useState } from "react";
import { CircuitIR, ErcReport, XRayArtifact } from "../types/circuit";

interface RawDetMeta {
  type: string;
  bbox: [number, number, number, number];
  ports: [number, number, number][];
  confidence: number;
}

interface OcrDetMeta {
  raw_text: string;
  bbox: [number, number, number, number];
  confidence: number;
  matched_component_id: string | null;
  matched_refdes: string | null;
}

export interface SketchOverlayProps {
  ir: CircuitIR;
  xrayArtifacts: XRayArtifact[];
  ercReport: ErcReport | null;
  fallbackImageUrl: string | null;
}

const PORT_COLORS = ["#dc2626", "#2563eb", "#16a34a", "#d97706"];

export const SketchOverlay: React.FC<SketchOverlayProps> = ({
  ir,
  xrayArtifacts,
  ercReport,
  fallbackImageUrl,
}) => {
  const [showBoxes, setShowBoxes] = useState(true);
  const [showPorts, setShowPorts] = useState(true);
  const [showWireMask, setShowWireMask] = useState(true);
  const [showOcr, setShowOcr] = useState(true);
  const [showErc, setShowErc] = useState(true);

  const byName = useMemo(
    () => new Map(xrayArtifacts.map((a) => [a.name, a])),
    [xrayArtifacts]
  );

  const baseArt = byName.get("normalized_rgb");
  const baseHref = baseArt
    ? `data:image/png;base64,${baseArt.image_b64}`
    : fallbackImageUrl;

  const wireMaskArt =
    byName.get("unet_binary") ??
    byName.get("morphed") ??
    xrayArtifacts.find((a) => a.stage === "wire");

  const [width, height] = ir.image_size;

  const detections: RawDetMeta[] = useMemo(() => {
    const detArt = byName.get("detections_ports");
    const raw = detArt?.metadata?.detections;
    if (Array.isArray(raw) && raw.length > 0) {
      return raw as RawDetMeta[];
    }
    return ir.components
      .filter((c) => c.sketch_geometry !== null)
      .map((c) => ({
        type: c.type,
        bbox: c.sketch_geometry!.bbox,
        ports: c.sketch_geometry!.port_coords.map(
          ([x, y]) => [x, y, 2] as [number, number, number]
        ),
        confidence: c.sketch_geometry!.confidence,
      }));
  }, [byName, ir.components]);

  const ocrDetections: OcrDetMeta[] = useMemo(() => {
    const ocrArt = byName.get("ocr_association");
    const raw = ocrArt?.metadata?.ocr_detections;
    if (Array.isArray(raw) && raw.length > 0) {
      return raw as OcrDetMeta[];
    }
    return ir.unresolved_texts.map((t) => ({
      raw_text: t.raw_text,
      bbox: t.bbox,
      confidence: t.confidence,
      matched_component_id: null,
      matched_refdes: null,
    }));
  }, [byName, ir.unresolved_texts]);

  const ercCallouts = (ercReport?.diagnostics ?? []).filter((d) => d.bbox !== null);

  if (!baseHref) {
    return (
      <div className="scroll-pane" style={{ color: "var(--chrome-muted)" }}>
        Upload a hand-drawn sketch or load a sample to inspect photo-aligned AI overlays.
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 12,
          padding: "7px 12px",
          background: "#f8fafc",
          borderBottom: "1px solid var(--chrome-border)",
          fontSize: 12,
        }}
      >
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
          <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} />
          YOLO26 Boxes ({detections.length})
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
          <input type="checkbox" checked={showPorts} onChange={(e) => setShowPorts(e.target.checked)} />
          Ordered Port Dots
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={showWireMask}
            onChange={(e) => setShowWireMask(e.target.checked)}
          />
          Wire Mask
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
          <input type="checkbox" checked={showOcr} onChange={(e) => setShowOcr(e.target.checked)} />
          OCR Boxes &amp; Confidences ({ocrDetections.length})
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
          <input type="checkbox" checked={showErc} onChange={(e) => setShowErc(e.target.checked)} />
          ERC Photo Callouts ({ercCallouts.length})
        </label>
      </div>

      <div
        className="scroll-pane"
        style={{ display: "flex", alignItems: "center", justifyContent: "center", background: "#1e293b" }}
      >
        <svg
          data-testid="sketch-overlay-svg"
          viewBox={`0 0 ${width} ${height}`}
          style={{
            maxWidth: "100%",
            maxHeight: "100%",
            width: "auto",
            height: "auto",
            background: "#ffffff",
            boxShadow: "0 4px 20px rgba(0,0,0,0.35)",
          }}
        >
          <image href={baseHref} x={0} y={0} width={width} height={height} />

          {showWireMask && wireMaskArt && (
            <>
              <defs>
                <mask
                  id="ink2sim-wire-mask"
                  style={{ maskType: "luminance" } as React.CSSProperties}
                >
                  <image
                    href={`data:image/png;base64,${wireMaskArt.image_b64}`}
                    x={0}
                    y={0}
                    width={width}
                    height={height}
                  />
                </mask>
              </defs>
              <rect
                data-testid="wire-mask-overlay-rect"
                x={0}
                y={0}
                width={width}
                height={height}
                fill="#00d4ff"
                fillOpacity={0.55}
                mask="url(#ink2sim-wire-mask)"
              />
            </>
          )}

          {showBoxes &&
            detections.map((det, idx) => {
              if (det.type === "text" && showOcr) {
                return null;
              }
              const [x1, y1, x2, y2] = det.bbox;
              const isUnsupported = det.type === "unsupported_symbol";
              const color = isUnsupported
                ? "#dc2626"
                : det.type === "text"
                  ? "#0284c7"
                  : det.type === "crossover"
                    ? "#9333ea"
                    : "#1d4ed8";
              const labelText = `${det.type} ${(det.confidence * 100).toFixed(0)}%`;
              const pillW = Math.max(58, labelText.length * 6.4 + 8);
              const pillY = y1 >= 22 ? y1 - 17 : y2 + 3;
              return (
                <g key={`det-${idx}`}>
                  <rect
                    x={x1}
                    y={y1}
                    width={Math.max(1, x2 - x1)}
                    height={Math.max(1, y2 - y1)}
                    fill={isUnsupported ? "rgba(220,38,38,0.14)" : "none"}
                    stroke={color}
                    strokeWidth={2.2}
                    strokeDasharray={isUnsupported ? "6 3" : undefined}
                  />
                  <rect
                    x={x1}
                    y={pillY}
                    width={pillW}
                    height={15}
                    rx={2}
                    fill={color}
                    fillOpacity={0.86}
                  />
                  <text
                    x={x1 + 4}
                    y={pillY + 11}
                    fill="#ffffff"
                    fontSize={10}
                    fontWeight={700}
                    fontFamily="monospace"
                  >
                    {labelText}
                  </text>
                </g>
              );
            })}

          {showPorts &&
            detections.flatMap((det, dIdx) =>
              det.ports.map(([px, py, vis], slotIdx) =>
                vis > 0 ? (
                  <g key={`port-${dIdx}-${slotIdx}`}>
                    <circle
                      cx={px}
                      cy={py}
                      r={5.5}
                      fill={PORT_COLORS[slotIdx % PORT_COLORS.length]}
                      stroke="#ffffff"
                      strokeWidth={1.8}
                    />
                    <text
                      x={px + 7}
                      y={py + 4}
                      fill="#0f172a"
                      stroke="#ffffff"
                      strokeWidth={2.5}
                      paintOrder="stroke"
                      fontSize={10}
                      fontWeight={800}
                      fontFamily="monospace"
                    >
                      p{slotIdx}
                    </text>
                  </g>
                ) : null
              )
            )}

          {showOcr &&
            ocrDetections.map((ocr, idx) => {
              const [x1, y1, x2, y2] = ocr.bbox;
              const matched = ocr.matched_component_id !== null;
              const color = matched ? "#0891b2" : "#d97706";
              return (
                <g key={`ocr-${idx}`}>
                  <rect
                    x={x1}
                    y={y1}
                    width={Math.max(1, x2 - x1)}
                    height={Math.max(1, y2 - y1)}
                    fill={matched ? "rgba(8,145,178,0.12)" : "rgba(217,119,6,0.16)"}
                    stroke={color}
                    strokeWidth={2}
                  />
                  <text
                    x={x1}
                    y={y2 + 14}
                    fill={color}
                    stroke="#ffffff"
                    strokeWidth={3}
                    paintOrder="stroke"
                    fontSize={12}
                    fontWeight={700}
                    fontFamily="monospace"
                  >
                    &ldquo;{ocr.raw_text}&rdquo; ({(ocr.confidence * 100).toFixed(0)}%)
                    {ocr.matched_refdes ? ` → ${ocr.matched_refdes}` : " [unmatched]"}
                  </text>
                </g>
              );
            })}

          {showErc &&
            ercCallouts.map((diag, idx) => {
              const [x1, y1, x2, y2] = diag.bbox!;
              return (
                <g key={`erc-photo-${idx}`}>
                  <rect
                    x={x1 - 4}
                    y={y1 - 4}
                    width={Math.max(12, x2 - x1 + 8)}
                    height={Math.max(12, y2 - y1 + 8)}
                    fill="rgba(220,38,38,0.16)"
                    stroke="#dc2626"
                    strokeWidth={3}
                    strokeDasharray="6 4"
                  />
                  <text
                    x={x1}
                    y={Math.max(16, y1 - 8)}
                    fill="#dc2626"
                    stroke="#ffffff"
                    strokeWidth={3}
                    paintOrder="stroke"
                    fontSize={12}
                    fontWeight={800}
                    fontFamily="monospace"
                  >
                    ! {diag.code}
                  </text>
                </g>
              );
            })}
        </svg>
      </div>
    </div>
  );
};
