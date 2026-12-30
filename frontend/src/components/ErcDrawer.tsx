import React from "react";
import { AnalysisMode, CircuitIR, ErcDiagnostic, ErcReport } from "../types/circuit";

export interface ErcDrawerProps {
  open: boolean;
  ercReport: ErcReport | null;
  ir: CircuitIR;
  analysisMode: AnalysisMode;
  bleedFloatingAc: boolean;
  onClose: () => void;
  onQuickFixGround: (netId: string) => void;
  onQuickFixAcStimulus: (compId: string) => void;
  onToggleBleedAc: (enabled: boolean) => void;
  onInspectComponent: (compId: string) => void;
}

export const ErcDrawer: React.FC<ErcDrawerProps> = ({
  open,
  ercReport,
  ir,
  analysisMode,
  bleedFloatingAc,
  onClose,
  onQuickFixGround,
  onQuickFixAcStimulus,
  onToggleBleedAc,
  onInspectComponent,
}) => {
  if (!open) {
    return null;
  }

  const diagnostics = [...(ercReport?.diagnostics ?? [])].sort((a, b) => {
    if (a.severity === b.severity) return 0;
    return a.severity === "error" ? -1 : 1;
  });

  const firstSource = ir.components.find((c) =>
    ["vdc", "vac", "idc", "iac"].includes(c.type)
  );
  const suggestedGround =
    ercReport?.suggested_ground_net_id ??
    ir.nets.find((n) => !n.is_ground)?.id ??
    null;

  const renderQuickAction = (diag: ErcDiagnostic) => {
    if (diag.code === "MISSING_GROUND" && suggestedGround) {
      return (
        <button
          type="button"
          className="lt-btn active"
          onClick={() => onQuickFixGround(suggestedGround)}
        >
          Set Ground &apos;0&apos; (Net {suggestedGround})
        </button>
      );
    }

    if (diag.code === "MISSING_AC_STIMULUS") {
      const targetCompId = diag.component_ids[0] ?? firstSource?.id;
      const targetComp = ir.components.find((c) => c.id === targetCompId);
      if (targetComp) {
        return (
          <button
            type="button"
            className="lt-btn active"
            onClick={() => onQuickFixAcStimulus(targetComp.id)}
          >
            Set {targetComp.refdes} AC = 1 V
          </button>
        );
      }
    }

    if (diag.code === "NO_DC_PATH_TO_GROUND" && analysisMode !== "op") {
      return (
        <label
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 6,
            fontSize: 12,
            cursor: "pointer",
          }}
        >
          <input
            type="checkbox"
            checked={bleedFloatingAc}
            onChange={(e) => onToggleBleedAc(e.target.checked)}
          />
          Add 1 GΩ DC-bleed resistor for AC convergence
        </label>
      );
    }

    if (diag.component_ids.length > 0) {
      return (
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {diag.component_ids.map((compId) => {
            const comp = ir.components.find((c) => c.id === compId);
            return (
              <button
                key={compId}
                type="button"
                className="lt-btn"
                onClick={() => onInspectComponent(compId)}
              >
                Edit {comp?.refdes ?? compId}
              </button>
            );
          })}
        </div>
      );
    }

    return null;
  };

  return (
    <div className="erc-drawer" role="region" aria-label="Static Physics ERC Inspector">
      <div className="lt-modal-header">
        <span>
          Static Physics ERC ({diagnostics.length}{" "}
          {diagnostics.length === 1 ? "diagnostic" : "diagnostics"})
        </span>
        <button type="button" className="lt-btn" onClick={onClose}>
          ✕
        </button>
      </div>

      <div className="erc-drawer-body">
        {diagnostics.length === 0 ? (
          <div style={{ color: "#166534", fontWeight: 600, fontSize: 12 }}>
            ✓ Static Physics ERC passed (Ground=&apos;0&apos;, zero dangling pins, valid DC path).
          </div>
        ) : (
          diagnostics.map((diag, idx) => (
            <div
              key={`${diag.code}-${idx}`}
              className={`erc-card ${diag.severity === "warning" ? "warning" : ""}`}
            >
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  fontWeight: 700,
                }}
              >
                <span>{diag.code}</span>
                <span style={{ textTransform: "uppercase" }}>{diag.severity}</span>
              </div>
              <div style={{ fontSize: 12 }}>{diag.message}</div>
              <div>{renderQuickAction(diag)}</div>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
