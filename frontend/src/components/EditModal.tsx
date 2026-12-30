import React, { useEffect, useState } from "react";
import {
  AddablePartType,
  CircuitIR,
  ComponentNode,
  NetNode,
} from "../types/circuit";
import {
  connectPinToNet,
  convertUnsupportedComponent,
  deleteComponentFromIr,
  flipComponentPolarity,
  formatSpiceValue,
  nextUniqueNetId,
  parseEngineeringValue,
  renameNetLabel,
  rotateComponent90,
  setGroundNetOnIr,
} from "../utils/siUnits";

export type EditTarget =
  | { kind: "component"; compId: string }
  | { kind: "net"; netId: string }
  | null;

export interface EditModalProps {
  target: EditTarget;
  ir: CircuitIR;
  onSaveIr: (nextIr: CircuitIR) => void;
  onClose: () => void;
}

const CONVERT_OPTIONS: readonly { value: AddablePartType; label: string }[] = [
  { value: "resistor", label: "Resistor (R)" },
  { value: "capacitor", label: "Capacitor (C)" },
  { value: "inductor", label: "Inductor (L)" },
  { value: "vdc", label: "DC Voltage Source (Vdc)" },
  { value: "vac", label: "AC Voltage Source (Vac)" },
  { value: "idc", label: "DC Current Source (Idc)" },
  { value: "iac", label: "AC Current Source (Iac)" },
  { value: "gnd", label: "Ground (GND)" },
];

const PASSIVE_TYPES = new Set(["resistor", "capacitor", "inductor"]);
const SOURCE_TYPES = new Set(["vdc", "vac", "idc", "iac"]);

function ComponentEditor({
  comp,
  ir,
  onSaveIr,
  onClose,
}: {
  comp: ComponentNode;
  ir: CircuitIR;
  onSaveIr: (nextIr: CircuitIR) => void;
  onClose: () => void;
}) {
  const isPassive = PASSIVE_TYPES.has(comp.type);
  const isSource = SOURCE_TYPES.has(comp.type);
  const isUnsupported = comp.type === "unsupported_symbol";

  const [refdes, setRefdes] = useState(comp.refdes);
  const [valueStr, setValueStr] = useState(
    comp.params.value_si !== null ? formatSpiceValue(comp.params.value_si) : ""
  );
  const [dcStr, setDcStr] = useState(
    comp.params.dc_value_si !== null ? formatSpiceValue(comp.params.dc_value_si) : ""
  );
  const [acMagStr, setAcMagStr] = useState(
    comp.params.ac_mag_si !== null ? formatSpiceValue(comp.params.ac_mag_si) : ""
  );
  const [acPhaseStr, setAcPhaseStr] = useState(String(comp.params.ac_phase_deg ?? 0));
  const [freqStr, setFreqStr] = useState(
    comp.params.freq_hz !== null ? formatSpiceValue(comp.params.freq_hz) : ""
  );
  const [pinMap, setPinMap] = useState<Record<string, string>>(
    Object.fromEntries(comp.pins.map((p) => [p.slot, p.net_id ?? ""]))
  );
  const [convertTo, setConvertTo] = useState<AddablePartType>("resistor");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const unitHint =
    comp.type === "resistor"
      ? "Ω (e.g., 10k, 470, 1Meg)"
      : comp.type === "capacitor"
        ? "F (e.g., 100n, 4.7µF)"
        : comp.type === "inductor"
          ? "H (e.g., 10mH, 100µH)"
          : comp.type === "idc" || comp.type === "iac"
            ? "A"
            : "V";

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    const trimmedRef = refdes.trim();
    if (!/^[A-Za-z0-9_]+$/.test(trimmedRef)) {
      setErrorMsg("RefDes must contain only letters, digits, and underscores.");
      return;
    }

    let nextIr = structuredClone(ir);
    const targetComp = nextIr.components.find((c) => c.id === comp.id);
    if (!targetComp) {
      onClose();
      return;
    }
    targetComp.refdes = trimmedRef;

    if (isPassive) {
      const parsed = parseEngineeringValue(valueStr);
      if (parsed === null) {
        setErrorMsg(
          `Invalid ${comp.type} value '${valueStr}'. Enter a positive SI value (e.g., 10k, 100n).`
        );
        return;
      }
      targetComp.params.value_si = parsed;
      targetComp.params.display_value = valueStr.trim();
    }

    if (isSource) {
      if (dcStr.trim() !== "") {
        const parsedDc = parseEngineeringValue(dcStr, { allowZeroOrNegative: true });
        if (parsedDc === null) {
          setErrorMsg(`Invalid DC magnitude '${dcStr}'.`);
          return;
        }
        targetComp.params.dc_value_si = parsedDc;
      } else {
        targetComp.params.dc_value_si = null;
      }

      if (acMagStr.trim() !== "") {
        const parsedAc = parseEngineeringValue(acMagStr, { allowZeroOrNegative: true });
        if (parsedAc === null || parsedAc < 0) {
          setErrorMsg(`Invalid AC magnitude '${acMagStr}'. Must be >= 0.`);
          return;
        }
        targetComp.params.ac_mag_si = parsedAc;
      } else {
        targetComp.params.ac_mag_si = null;
      }

      const parsedPhase = Number(acPhaseStr.trim() === "" ? "0" : acPhaseStr);
      if (!Number.isFinite(parsedPhase)) {
        setErrorMsg(`Invalid AC phase '${acPhaseStr}'.`);
        return;
      }
      targetComp.params.ac_phase_deg = parsedPhase;

      if (freqStr.trim() !== "") {
        const parsedFreq = parseEngineeringValue(freqStr);
        if (parsedFreq === null) {
          setErrorMsg(`Invalid frequency '${freqStr}'. Must be > 0.`);
          return;
        }
        targetComp.params.freq_hz = parsedFreq;
      } else {
        targetComp.params.freq_hz = null;
      }
    }

    if (targetComp.provenance === "detected") {
      targetComp.provenance = "user_edited";
    }

    for (const pin of targetComp.pins) {
      const selectedNet = pinMap[pin.slot] ?? "";
      if (selectedNet === "__NEW__") {
        const freshNet = nextUniqueNetId(nextIr);
        nextIr = connectPinToNet(nextIr, comp.id, pin.slot, freshNet);
      } else {
        nextIr = connectPinToNet(
          nextIr,
          comp.id,
          pin.slot,
          selectedNet === "" ? null : selectedNet
        );
      }
    }

    onSaveIr(nextIr);
    onClose();
  };

  return (
    <form onSubmit={handleSave}>
      <div className="lt-modal-header">
        <span>
          Edit {comp.type.toUpperCase()} — {comp.refdes}
        </span>
        <button type="button" className="lt-btn" onClick={onClose}>
          ✕
        </button>
      </div>

      <div className="lt-modal-body">
        {isUnsupported && (
          <div className="erc-card">
            <strong>Unsupported Symbol Refusal</strong>
            <span style={{ fontSize: 12 }}>
              This symbol is outside v1 RLC scope and blocks simulation until converted or deleted.
            </span>
            <div style={{ display: "flex", gap: 6, alignItems: "center", marginTop: 4 }}>
              <select
                aria-label="Convert to type"
                className="lt-select"
                value={convertTo}
                onChange={(e) => setConvertTo(e.target.value as AddablePartType)}
              >
                {CONVERT_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="lt-btn active"
                onClick={() => {
                  onSaveIr(convertUnsupportedComponent(ir, comp.id, convertTo));
                  onClose();
                }}
              >
                Convert
              </button>
            </div>
          </div>
        )}

        {!isUnsupported && (
          <>
            <div className="lt-field">
              <label htmlFor="edit-refdes">RefDes</label>
              <input
                id="edit-refdes"
                value={refdes}
                onChange={(e) => setRefdes(e.target.value)}
              />
            </div>

            {isPassive && (
              <div className="lt-field">
                <label htmlFor="edit-value">Value ({unitHint})</label>
                <input
                  id="edit-value"
                  value={valueStr}
                  placeholder="e.g. 10k, 100n"
                  onChange={(e) => setValueStr(e.target.value)}
                  autoFocus
                />
              </div>
            )}

            {isSource && (
              <>
                <div className="lt-field">
                  <label htmlFor="edit-dc">DC Magnitude ({unitHint})</label>
                  <input
                    id="edit-dc"
                    value={dcStr}
                    placeholder="e.g. 5, 12V"
                    onChange={(e) => setDcStr(e.target.value)}
                  />
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                  <div className="lt-field">
                    <label htmlFor="edit-ac-mag">AC Magnitude ({unitHint})</label>
                    <input
                      id="edit-ac-mag"
                      value={acMagStr}
                      placeholder="e.g. 1"
                      onChange={(e) => setAcMagStr(e.target.value)}
                    />
                  </div>
                  <div className="lt-field">
                    <label htmlFor="edit-ac-phase">AC Phase (deg)</label>
                    <input
                      id="edit-ac-phase"
                      value={acPhaseStr}
                      onChange={(e) => setAcPhaseStr(e.target.value)}
                    />
                  </div>
                </div>
                <div className="lt-field">
                  <label htmlFor="edit-freq">Nominal Freq (Hz, optional)</label>
                  <input
                    id="edit-freq"
                    value={freqStr}
                    placeholder="e.g. 1k"
                    onChange={(e) => setFreqStr(e.target.value)}
                  />
                </div>
              </>
            )}

            {comp.pins.length > 0 && (
              <div className="lt-field">
                <label>Pin Net Bindings (Authoritative)</label>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {comp.pins.map((pin) => (
                    <div
                      key={pin.slot}
                      style={{ display: "flex", alignItems: "center", gap: 8 }}
                    >
                      <span
                        style={{
                          width: 48,
                          fontFamily: "var(--font-mono)",
                          fontWeight: 600,
                          fontSize: 12,
                        }}
                      >
                        {pin.slot}:
                      </span>
                      <select
                        aria-label={`Pin ${pin.slot} net`}
                        className="lt-select"
                        style={{ flex: 1 }}
                        value={pinMap[pin.slot] ?? ""}
                        onChange={(e) =>
                          setPinMap((prev) => ({
                            ...prev,
                            [pin.slot]: e.target.value,
                          }))
                        }
                      >
                        <option value="">(Unconnected)</option>
                        {ir.nets.map((n) => (
                          <option key={n.id} value={n.id}>
                            {n.is_ground
                              ? "0 (GND)"
                              : n.label
                                ? `${n.id} (${n.label})`
                                : n.id}
                          </option>
                        ))}
                        <option value="__NEW__">+ Create new net</option>
                      </select>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {comp.pins.length === 2 && (
                <button
                  type="button"
                  className="lt-btn"
                  onClick={() => {
                    onSaveIr(flipComponentPolarity(ir, comp.id));
                    onClose();
                  }}
                >
                  Flip +/- (180°)
                </button>
              )}
              <button
                type="button"
                className="lt-btn"
                onClick={() => {
                  onSaveIr(rotateComponent90(ir, comp.id));
                  onClose();
                }}
              >
                Rotate 90°
              </button>
            </div>
          </>
        )}

        {errorMsg && (
          <div role="alert" className="lt-field-error">
            {errorMsg}
          </div>
        )}
      </div>

      <div className="lt-modal-footer">
        <button
          type="button"
          className="lt-btn danger"
          onClick={() => {
            onSaveIr(deleteComponentFromIr(ir, comp.id));
            onClose();
          }}
        >
          Delete
        </button>
        <div style={{ display: "flex", gap: 6 }}>
          <button type="button" className="lt-btn" onClick={onClose}>
            Cancel
          </button>
          {!isUnsupported && (
            <button type="submit" className="lt-btn run">
              Save
            </button>
          )}
        </div>
      </div>
    </form>
  );
}

function NetEditor({
  net,
  ir,
  onSaveIr,
  onClose,
}: {
  net: NetNode;
  ir: CircuitIR;
  onSaveIr: (nextIr: CircuitIR) => void;
  onClose: () => void;
}) {
  const [label, setLabel] = useState(net.label ?? "");

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    onSaveIr(renameNetLabel(ir, net.id, label));
    onClose();
  };

  return (
    <form onSubmit={handleSave}>
      <div className="lt-modal-header">
        <span>Edit Net — {net.is_ground ? "0 (GND)" : net.id}</span>
        <button type="button" className="lt-btn" onClick={onClose}>
          ✕
        </button>
      </div>
      <div className="lt-modal-body">
        <div className="lt-field">
          <label htmlFor="edit-net-label">Net Label (e.g., VIN, VOUT)</label>
          <input
            id="edit-net-label"
            value={label}
            placeholder={net.id}
            onChange={(e) => setLabel(e.target.value)}
            autoFocus
          />
        </div>
        {!net.is_ground && (
          <button
            type="button"
            className="lt-btn active"
            onClick={() => {
              onSaveIr(setGroundNetOnIr(ir, net.id));
              onClose();
            }}
          >
            Set as Ground (0)
          </button>
        )}
      </div>
      <div className="lt-modal-footer">
        <span style={{ fontSize: 11, color: "var(--chrome-muted)" }}>
          Net ID: {net.id}
        </span>
        <div style={{ display: "flex", gap: 6 }}>
          <button type="button" className="lt-btn" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="lt-btn run">
            Save
          </button>
        </div>
      </div>
    </form>
  );
}

export const EditModal: React.FC<EditModalProps> = ({
  target,
  ir,
  onSaveIr,
  onClose,
}) => {
  useEffect(() => {
    if (!target) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [target, onClose]);

  if (!target) {
    return null;
  }

  const comp =
    target.kind === "component"
      ? ir.components.find((c) => c.id === target.compId) ?? null
      : null;
  const net =
    target.kind === "net"
      ? ir.nets.find((n) => n.id === target.netId) ?? null
      : null;

  if (!comp && !net) {
    return null;
  }

  return (
    <div
      className="modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="lt-modal" role="dialog" aria-modal="true">
        {comp && (
          <ComponentEditor
            key={comp.id}
            comp={comp}
            ir={ir}
            onSaveIr={onSaveIr}
            onClose={onClose}
          />
        )}
        {net && (
          <NetEditor
            key={net.id}
            net={net}
            ir={ir}
            onSaveIr={onSaveIr}
            onClose={onClose}
          />
        )}
      </div>
    </div>
  );
};
