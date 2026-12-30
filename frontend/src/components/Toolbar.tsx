import React, { useRef, useState } from "react";
import {
  AcSweepConfig,
  AddablePartType,
  HealthResponse,
  PipelineMode,
  SampleEntry,
  ToolMode,
} from "../types/circuit";
import { parseEngineeringValue } from "../utils/siUnits";

export type UiAnalysisTab = "op" | "ac";

export interface ToolbarProps {
  health: HealthResponse | null;
  samples: SampleEntry[];
  busy: boolean;
  uiAnalysis: UiAnalysisTab;
  acConfig: AcSweepConfig;
  toolMode: ToolMode;
  addPartType: AddablePartType;
  pipelineMode: PipelineMode;
  canUndo: boolean;
  canRedo: boolean;
  onUploadFile: (file: File) => void;
  onSelectSample: (sample: SampleEntry) => void;
  onRun: () => void;
  onChangeUiAnalysis: (mode: UiAnalysisTab) => void;
  onChangeAcConfig: (cfg: AcSweepConfig) => void;
  onChangeToolMode: (mode: ToolMode) => void;
  onSelectAddPart: (part: AddablePartType) => void;
  onUndo: () => void;
  onRedo: () => void;
  onChangePipelineMode: (mode: PipelineMode) => void;
  onExportCir: () => void;
  onExportJson: () => void;
  onExportSvg: () => void;
}

const ADDABLE_PARTS: readonly { value: AddablePartType; label: string }[] = [
  { value: "gnd", label: "GND" },
  { value: "resistor", label: "R (Resistor)" },
  { value: "capacitor", label: "C (Capacitor)" },
  { value: "inductor", label: "L (Inductor)" },
  { value: "vdc", label: "Vdc" },
  { value: "vac", label: "Vac" },
  { value: "idc", label: "Idc" },
  { value: "iac", label: "Iac" },
];

export const Toolbar: React.FC<ToolbarProps> = ({
  health,
  samples,
  busy,
  uiAnalysis,
  acConfig,
  toolMode,
  addPartType,
  pipelineMode,
  canUndo,
  canRedo,
  onUploadFile,
  onSelectSample,
  onRun,
  onChangeUiAnalysis,
  onChangeAcConfig,
  onChangeToolMode,
  onSelectAddPart,
  onUndo,
  onRedo,
  onChangePipelineMode,
  onExportCir,
  onExportJson,
  onExportSvg,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [samplesOpen, setSamplesOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [fStartText, setFStartText] = useState(String(acConfig.f_start_hz));
  const [fStopText, setFStopText] = useState("1Meg");
  const [ptsText, setPtsText] = useState(String(acConfig.pts_per_decade));

  const isGpu = Boolean(health?.onnx_providers.some((p) => p.includes("CUDA")));
  const modelsLoaded = health ? health.models_loaded : true;

  const commitAcField = (fStartRaw: string, fStopRaw: string, ptsRaw: string) => {
    const fStart = parseEngineeringValue(fStartRaw) ?? acConfig.f_start_hz;
    const fStop = parseEngineeringValue(fStopRaw) ?? acConfig.f_stop_hz;
    const pts = Math.max(5, Math.min(500, Math.round(Number(ptsRaw) || acConfig.pts_per_decade)));
    if (fStop > fStart) {
      onChangeAcConfig({ f_start_hz: fStart, f_stop_hz: fStop, pts_per_decade: pts });
    }
  };

  return (
    <header className="lt-toolbar">
      <div className="lt-brand">
        <span>ink2sim</span>
        {health ? (
          modelsLoaded ? (
            <span
              className={`lt-brand-badge ${isGpu ? "gpu" : ""}`}
              title={`${health.onnx_providers.join(", ")} · ${health.ngspice_version}`}
            >
              {isGpu ? "CUDA" : "CPU"}
              {health.manifest_version ? ` · ${health.manifest_version}` : ""}
            </span>
          ) : (
            <span
              className="lt-brand-badge offline"
              title="ONNX perception weights are not loaded; manual schematic editing & simulation remain active."
            >
              Weights Offline
            </span>
          )
        ) : (
          <span className="lt-brand-badge">Connecting…</span>
        )}
      </div>

      {/* Upload & Sample Gallery */}
      <div className="lt-group">
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*,.json"
          style={{ display: "none" }}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) {
              onUploadFile(file);
              e.target.value = "";
            }
          }}
        />
        <button
          type="button"
          className="lt-btn"
          disabled={busy}
          onClick={() => fileInputRef.current?.click()}
        >
          Upload Sketch
        </button>

        <button
          type="button"
          className={`lt-btn ${samplesOpen ? "active" : ""}`}
          disabled={busy || samples.length === 0}
          onClick={() => {
            setSamplesOpen((o) => !o);
            setExportOpen(false);
          }}
        >
          Samples ▾
        </button>

        {samplesOpen && (
          <div className="lt-popover" role="menu">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className="lt-sample-item"
                onClick={() => {
                  setSamplesOpen(false);
                  onSelectSample(s);
                }}
              >
                <span className="lt-sample-title">
                  <span>{s.title}</span>
                  <span className={`lt-tag ${s.category}`}>{s.recommended_analysis}</span>
                </span>
                <span className="lt-sample-desc">{s.description}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="lt-sep" />

      {/* Run & Analysis Controls */}
      <div className="lt-group">
        <button type="button" className="lt-btn run" disabled={busy} onClick={onRun}>
          {busy ? "Running…" : "▶ Run"}
        </button>

        <div className="lt-segmented" role="group" aria-label="Analysis mode">
          <button
            type="button"
            className={uiAnalysis === "op" ? "active" : ""}
            onClick={() => onChangeUiAnalysis("op")}
          >
            .op DC
          </button>
          <button
            type="button"
            className={uiAnalysis === "ac" ? "active" : ""}
            onClick={() => onChangeUiAnalysis("ac")}
          >
            .ac Bode
          </button>
        </div>

        {uiAnalysis === "ac" && (
          <div className="lt-group" title="AC Decade Sweep (f_start, f_stop, pts/dec)">
            <input
              aria-label="AC f_start"
              className="lt-inline-input"
              value={fStartText}
              onChange={(e) => setFStartText(e.target.value)}
              onBlur={() => commitAcField(fStartText, fStopText, ptsText)}
            />
            <span style={{ fontSize: 11, color: "var(--chrome-muted)" }}>–</span>
            <input
              aria-label="AC f_stop"
              className="lt-inline-input"
              value={fStopText}
              onChange={(e) => setFStopText(e.target.value)}
              onBlur={() => commitAcField(fStartText, fStopText, ptsText)}
            />
            <input
              aria-label="AC pts per decade"
              className="lt-inline-input"
              style={{ width: 44 }}
              value={ptsText}
              onChange={(e) => setPtsText(e.target.value)}
              onBlur={() => commitAcField(fStartText, fStopText, ptsText)}
            />
          </div>
        )}
      </div>

      <div className="lt-sep" />

      {/* Schematic Edit Tools */}
      <div className="lt-group">
        <button
          type="button"
          className={`lt-btn ${toolMode === "probe" ? "active" : ""}`}
          onClick={() => onChangeToolMode("probe")}
        >
          Probe
        </button>

        <select
          aria-label="Add part type"
          className="lt-select"
          value={toolMode === "add" ? addPartType : ""}
          onChange={(e) => {
            const val = e.target.value as AddablePartType | "";
            if (val) {
              onSelectAddPart(val);
            }
          }}
        >
          <option value="">+ Add Part</option>
          {ADDABLE_PARTS.map((p) => (
            <option key={p.value} value={p.value}>
              {p.label}
            </option>
          ))}
        </select>

        <button
          type="button"
          className={`lt-btn ${toolMode === "wire" ? "active" : ""}`}
          onClick={() => onChangeToolMode(toolMode === "wire" ? "probe" : "wire")}
        >
          Wire
        </button>

        <button
          type="button"
          className={`lt-btn ${toolMode === "label" ? "active" : ""}`}
          onClick={() => onChangeToolMode(toolMode === "label" ? "probe" : "label")}
        >
          Label
        </button>

        <button
          type="button"
          className={`lt-btn ${toolMode === "delete" ? "active" : ""}`}
          onClick={() => onChangeToolMode(toolMode === "delete" ? "probe" : "delete")}
        >
          Delete
        </button>

        <button type="button" className="lt-btn" disabled={!canUndo} onClick={onUndo}>
          Undo
        </button>
        <button type="button" className="lt-btn" disabled={!canRedo} onClick={onRedo}>
          Redo
        </button>
      </div>

      <div className="lt-sep" />

      {/* Pipeline Mode Switcher & Export */}
      <div className="lt-group" style={{ marginLeft: "auto" }}>
        <select
          aria-label="Pipeline mode"
          className="lt-select"
          disabled={busy || !modelsLoaded}
          value={pipelineMode}
          onChange={(e) => onChangePipelineMode(e.target.value as PipelineMode)}
        >
          <option value="dl_hybrid">DL Hybrid (YOLO26 + U-Net++)</option>
          <option value="ip_baseline">Classical IP Baseline</option>
        </select>

        <button
          type="button"
          className={`lt-btn ${exportOpen ? "active" : ""}`}
          onClick={() => {
            setExportOpen((o) => !o);
            setSamplesOpen(false);
          }}
        >
          Export ▾
        </button>

        {exportOpen && (
          <div className="lt-popover lt-popover-right" style={{ minWidth: 190 }}>
            <button
              type="button"
              className="lt-sample-item"
              onClick={() => {
                setExportOpen(false);
                onExportCir();
              }}
            >
              <span className="lt-sample-title">SPICE Netlist (.cir)</span>
              <span className="lt-sample-desc">Compiled via production ERC</span>
            </button>
            <button
              type="button"
              className="lt-sample-item"
              onClick={() => {
                setExportOpen(false);
                onExportJson();
              }}
            >
              <span className="lt-sample-title">CircuitIR JSON (.json)</span>
              <span className="lt-sample-desc">Full typed schematic &amp; geometry</span>
            </button>
            <button
              type="button"
              className="lt-sample-item"
              onClick={() => {
                setExportOpen(false);
                onExportSvg();
              }}
            >
              <span className="lt-sample-title">Schematic Vector (.svg)</span>
              <span className="lt-sample-desc">Standalone LTspice SVG export</span>
            </button>
          </div>
        )}
      </div>
    </header>
  );
};
