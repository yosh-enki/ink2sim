import React from "react";
import {
  AnalysisMode,
  CircuitIR,
  ProbeTrace,
  SimulationResult,
} from "../types/circuit";
import { BodePlotter } from "./BodePlotter";
import { DcOpTable } from "./DcOpTable";

export interface WaveformPaneProps {
  analysisMode: AnalysisMode;
  simulation: SimulationResult | null;
  ir: CircuitIR;
  ngspiceVersion?: string;
  traces: ProbeTrace[];
  showDcLabels: boolean;
  onToggleDcLabels: () => void;
  onToggleNetProbe: (netId: string) => void;
  onToggleComponentProbe: (compRefdes: string) => void;
  onRemoveTrace: (trace: ProbeTrace) => void;
  onOpenErc: () => void;
}

export const WaveformPane: React.FC<WaveformPaneProps> = ({
  analysisMode,
  simulation,
  ir,
  ngspiceVersion = "ngspice",
  traces,
  showDcLabels,
  onToggleDcLabels,
  onToggleNetProbe,
  onToggleComponentProbe,
  onRemoveTrace,
  onOpenErc,
}) => {
  const probedNets = traces.filter((t) => t.kind === "voltage").map((t) => t.key);
  const probedComponents = traces.filter((t) => t.kind === "current").map((t) => t.key);

  const availableVoltageNets = simulation?.ac_sweep
    ? Object.keys(simulation.ac_sweep.node_traces)
    : [];
  const availableCurrentDevs = simulation?.ac_sweep
    ? Object.keys(simulation.ac_sweep.branch_traces)
    : [];

  return (
    <div className="pane-right">
      <div className="raw-header">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <strong style={{ color: "#f8fafc" }}>circuit.raw</strong>
          <span style={{ color: "#94a3b8", fontSize: 11 }}>
            {analysisMode === "op" ? ".op DC Operating Point" : ".ac Bode Magnitude & Phase"}
          </span>
        </div>

        {analysisMode !== "op" && simulation?.converged && simulation.ac_sweep && (
          <select
            aria-label="Add trace"
            className="lt-select"
            style={{
              height: 22,
              background: "#0f172a",
              color: "#e2e8f0",
              borderColor: "#334155",
              fontSize: 11,
            }}
            value=""
            onChange={(e) => {
              const val = e.target.value;
              if (val.startsWith("V:")) {
                onToggleNetProbe(val.slice(2));
              } else if (val.startsWith("I:")) {
                onToggleComponentProbe(val.slice(2));
              }
            }}
          >
            <option value="">+ Add Trace</option>
            {availableVoltageNets.map((netId) => (
              <option key={`V:${netId}`} value={`V:${netId}`}>
                V({netId})
              </option>
            ))}
            {availableCurrentDevs.map((refdes) => (
              <option key={`I:${refdes}`} value={`I:${refdes}`}>
                I({refdes})
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="scope-body">
        {!simulation ? (
          <div
            style={{
              padding: 20,
              color: "#94a3b8",
              fontFamily: "var(--font-mono)",
              fontSize: 12,
            }}
          >
            Upload a hand-drawn circuit sketch or choose a sample, then click{" "}
            <strong style={{ color: "#22c55e" }}>▶ Run</strong> to execute real{" "}
            <code>{ngspiceVersion}</code>.
          </div>
        ) : !simulation.converged ? (
          <div
            style={{
              padding: 18,
              display: "flex",
              flexDirection: "column",
              gap: 10,
              fontFamily: "var(--font-mono)",
            }}
          >
            <div
              style={{
                border: "1px solid #dc2626",
                background: "#1f0909",
                borderRadius: 4,
                padding: 12,
                color: "#fecaca",
              }}
            >
              <strong style={{ color: "#f87171", fontSize: 13 }}>
                Simulation Blocked — {simulation.error_code ?? "ERC_FAILED"}
              </strong>
              <p style={{ margin: "6px 0 8px", fontSize: 12, color: "#fca5a5" }}>
                Zero electrical values are displayed because Static Physics ERC or ngspice
                did not converge. Resolve the diagnostics below:
              </p>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 11, color: "#fde68a" }}>
                {simulation.erc_report.diagnostics.map((d, idx) => (
                  <li key={`${d.code}-${idx}`} style={{ marginBottom: 4 }}>
                    <strong>{d.code}</strong>: {d.message}
                  </li>
                ))}
              </ul>
              <div style={{ marginTop: 10 }}>
                <button type="button" className="lt-btn active" onClick={onOpenErc}>
                  Open ERC Inspector
                </button>
              </div>
            </div>
          </div>
        ) : analysisMode === "op" ? (
          simulation.dc_op ? (
            <DcOpTable
              dcOp={simulation.dc_op}
              ir={ir}
              ngspiceVersion={ngspiceVersion}
              probedNets={probedNets}
              probedComponents={probedComponents}
              showDcLabels={showDcLabels}
              onToggleDcLabels={onToggleDcLabels}
              onToggleNetProbe={onToggleNetProbe}
              onToggleComponentProbe={onToggleComponentProbe}
            />
          ) : (
            <div style={{ padding: 16, color: "#94a3b8", fontFamily: "var(--font-mono)" }}>
              No DC operating-point table returned. Click ▶ Run in .op DC mode.
            </div>
          )
        ) : simulation.ac_sweep ? (
          <BodePlotter
            acSweep={simulation.ac_sweep}
            traces={traces}
            onRemoveTrace={onRemoveTrace}
          />
        ) : (
          <div style={{ padding: 16, color: "#94a3b8", fontFamily: "var(--font-mono)" }}>
            No AC frequency sweep data returned. Click ▶ Run in .ac Bode mode.
          </div>
        )}
      </div>
    </div>
  );
};
