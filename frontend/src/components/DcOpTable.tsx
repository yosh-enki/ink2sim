import React from "react";
import { CircuitIR, DcOpResult } from "../types/circuit";
import { formatEngineeringValue } from "../utils/siUnits";

export interface DcOpTableProps {
  dcOp: DcOpResult;
  ir: CircuitIR;
  ngspiceVersion?: string;
  probedNets: string[];
  probedComponents: string[];
  showDcLabels: boolean;
  onToggleDcLabels: () => void;
  onToggleNetProbe: (netId: string) => void;
  onToggleComponentProbe: (compRefdes: string) => void;
}

export const DcOpTable: React.FC<DcOpTableProps> = ({
  dcOp,
  ir,
  ngspiceVersion = "ngspice",
  probedNets,
  probedComponents,
  showDcLabels,
  onToggleDcLabels,
  onToggleNetProbe,
  onToggleComponentProbe,
}) => {
  const netLabels = new Map(ir.nets.map((n) => [n.id, n.label || n.id]));
  const nodeEntries = Object.entries(dcOp.node_voltages).sort(([a], [b]) =>
    a.localeCompare(b)
  );
  const compKeys = Array.from(
    new Set([
      ...Object.keys(dcOp.branch_currents),
      ...Object.keys(dcOp.element_powers),
    ])
  ).sort();

  return (
    <div style={{ padding: 10, background: "#000000", flex: 1, overflow: "auto" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 10,
        }}
      >
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "#94a3b8" }}>
          .op DC Operating Point (Real {ngspiceVersion})
        </span>
        <button
          type="button"
          className={`lt-btn ${showDcLabels ? "active" : ""}`}
          onClick={onToggleDcLabels}
        >
          {showDcLabels ? "Hide DC Labels on Schematic" : "Show DC Labels on Schematic"}
        </button>
      </div>

      <h4
        style={{
          margin: "8px 0 4px",
          fontFamily: "var(--font-mono)",
          fontSize: 11,
          color: "#22c55e",
          textTransform: "uppercase",
        }}
      >
        Node Voltages
      </h4>
      <table className="dc-table">
        <thead>
          <tr>
            <th>Node</th>
            <th>Voltage V(node)</th>
          </tr>
        </thead>
        <tbody>
          {nodeEntries.map(([netId, voltage]) => {
            const label = netLabels.get(netId) ?? netId;
            const probed = probedNets.includes(netId);
            return (
              <tr
                key={netId}
                className={`clickable ${probed ? "probed" : ""}`}
                onClick={() => onToggleNetProbe(netId)}
              >
                <td style={{ color: probed ? "#22c55e" : "#e5e7eb" }}>
                  V({label})
                </td>
                <td>{formatEngineeringValue(voltage, "V")}</td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <h4
        style={{
          margin: "14px 0 4px",
          fontFamily: "var(--font-mono)",
          fontSize: 11,
          color: "#00e5ff",
          textTransform: "uppercase",
        }}
      >
        Branch Currents &amp; Power Dissipation
      </h4>
      <table className="dc-table">
        <thead>
          <tr>
            <th>Device</th>
            <th>Current I(dev)</th>
            <th>Power P(dev)</th>
          </tr>
        </thead>
        <tbody>
          {compKeys.map((refdes) => {
            const curr = dcOp.branch_currents[refdes];
            const pwr = dcOp.element_powers[refdes];
            const probed = probedComponents.includes(refdes);
            return (
              <tr
                key={refdes}
                className={`clickable ${probed ? "probed" : ""}`}
                onClick={() => onToggleComponentProbe(refdes)}
              >
                <td style={{ color: probed ? "#00e5ff" : "#e5e7eb" }}>
                  {refdes}
                </td>
                <td>{curr !== undefined ? formatEngineeringValue(curr, "A") : "—"}</td>
                <td>{pwr !== undefined ? formatEngineeringValue(pwr, "W") : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
};
