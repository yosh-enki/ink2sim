import React, { useState } from "react";
import { SimulationResult } from "../types/circuit";

export interface NetlistViewerProps {
  simulation: SimulationResult | null;
  ngspiceVersion?: string;
  onDownloadCir: () => void;
}

function renderHighlightedLine(line: string, idx: number) {
  const trimmed = line.trim();
  let color = "#0f172a";
  let fontWeight: number = 400;
  if (trimmed.startsWith("*")) {
    color = "#15803d";
  } else if (trimmed.startsWith(".")) {
    color = "#1d4ed8";
    fontWeight = 700;
  } else if (/^[RLCVIrlcvi]/.test(trimmed)) {
    fontWeight = 600;
  }

  return (
    <div key={idx} style={{ color, fontWeight, whiteSpace: "pre" }}>
      <span style={{ color: "#94a3b8", userSelect: "none", marginRight: 10 }}>
        {String(idx + 1).padStart(2, " ")}
      </span>
      {line}
    </div>
  );
}

export const NetlistViewer: React.FC<NetlistViewerProps> = ({
  simulation,
  ngspiceVersion = "ngspice",
  onDownloadCir,
}) => {
  const [copied, setCopied] = useState(false);

  const netlist = simulation?.netlist ?? "";
  const bleedNodes = simulation?.injected_bleed_nodes ?? [];

  const handleCopy = async () => {
    if (!netlist || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(netlist);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors in headless environments
    }
  };

  return (
    <div className="scroll-pane">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 8,
        }}
      >
        <strong>Compiled 3-Section SPICE Netlist ({ngspiceVersion})</strong>
        <div style={{ display: "flex", gap: 6 }}>
          <button type="button" className="lt-btn" disabled={!netlist} onClick={handleCopy}>
            {copied ? "Copied!" : "Copy .cir"}
          </button>
          <button type="button" className="lt-btn active" onClick={onDownloadCir}>
            Download .cir
          </button>
        </div>
      </div>

      {bleedNodes.length > 0 && (
        <div className="erc-card warning" style={{ marginBottom: 10 }}>
          <strong>Explicit AC DC-Bleed Active</strong>
          <span style={{ fontSize: 12 }}>
            1 GΩ DC-bleed resistor(s) injected for AC convergence on floating capacitive node(s):{" "}
            <code>{bleedNodes.join(", ")}</code>
          </span>
        </div>
      )}

      {netlist ? (
        <div className="netlist-pre">
          {netlist.split("\n").map((line, idx) => renderHighlightedLine(line, idx))}
        </div>
      ) : (
        <div className="netlist-pre" style={{ color: "var(--chrome-muted)" }}>
          No compiled SPICE netlist yet. Run a valid simulation or resolve blocking ERC issues.
        </div>
      )}

      <div style={{ marginTop: 14 }}>
        <strong style={{ display: "block", marginBottom: 6 }}>
          {ngspiceVersion} Execution Log ({simulation ? `${simulation.elapsed_ms.toFixed(1)} ms` : "—"})
        </strong>
        <pre
          className="netlist-pre"
          style={{
            background: "#0f172a",
            color: "#e2e8f0",
            borderColor: "#334155",
            maxHeight: 240,
            overflow: "auto",
          }}
        >
          {simulation?.ngspice_log || "(no ngspice output yet)"}
        </pre>
      </div>
    </div>
  );
};
