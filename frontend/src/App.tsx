import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiClient } from "./api/client";
import { TRACE_PALETTE } from "./components/BodePlotter";
import { EditModal, EditTarget } from "./components/EditModal";
import { ErcDrawer } from "./components/ErcDrawer";
import { IpVsDlXray } from "./components/IpVsDlXray";
import { NetlistViewer } from "./components/NetlistViewer";
import {
  HoverInfo,
  PinTarget,
  SchematicCanvas,
  serializeSchematicSvg,
  WireConnectTarget,
} from "./components/SchematicCanvas";
import { SketchOverlay } from "./components/SketchOverlay";
import { StatusBar } from "./components/StatusBar";
import { Toolbar, UiAnalysisTab } from "./components/Toolbar";
import { WaveformPane } from "./components/WaveformPane";
import {
  AcSweepConfig,
  AddablePartType,
  AnalysisMode,
  CircuitIR,
  ErcReport,
  HealthResponse,
  PipelineMode,
  ProbeTrace,
  SampleEntry,
  SimulationResult,
  ToolMode,
  XRayArtifact,
} from "./types/circuit";
import {
  addPartToIr,
  connectPinToNet,
  createEmptyCircuitIr,
  deleteComponentFromIr,
  mergeNets,
  nextUniqueNetId,
  setGroundNetOnIr,
  setSourceAcStimulus,
} from "./utils/siUnits";

type LeftTab = "asc" | "overlay" | "xray" | "cir";

interface ActiveImage {
  blob: Blob;
  filename: string;
  objectUrl: string | null;
}

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function pickDefaultTraces(
  ir: CircuitIR,
  sim: SimulationResult | null
): ProbeTrace[] {
  if (!sim?.converged || !sim.ac_sweep) {
    return [];
  }
  const nodeEntries = Object.entries(sim.ac_sweep.node_traces);
  if (nodeEntries.length === 0) {
    return [];
  }
  // Prefer an output node with a detected -3 dB cutoff, then explicit OUT label, then highest dynamic range.
  const withCutoff = nodeEntries.find(([, tr]) => tr.cutoff_hz.length > 0);
  const namedOut = nodeEntries.find(([k]) => /out/i.test(k));
  const mostDynamic = [...nodeEntries].sort(([, a], [, b]) => {
    const spanA =
      a.mag_db.length > 0 ? Math.max(...a.mag_db) - Math.min(...a.mag_db) : 0;
    const spanB =
      b.mag_db.length > 0 ? Math.max(...b.mag_db) - Math.min(...b.mag_db) : 0;
    return spanB - spanA;
  })[0];
  const preferred = (withCutoff ?? namedOut ?? mostDynamic)[0];
  const net = ir.nets.find((n) => n.id === preferred);
  return [
    {
      kind: "voltage",
      key: preferred,
      label: `V(${net?.label || preferred})`,
      color: TRACE_PALETTE[0],
    },
  ];
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleEntry[]>([]);
  const [activeImage, setActiveImage] = useState<ActiveImage | null>(null);

  const [ir, setIr] = useState<CircuitIR>(() => createEmptyCircuitIr());
  const [past, setPast] = useState<CircuitIR[]>([]);
  const [future, setFuture] = useState<CircuitIR[]>([]);

  const [ercReport, setErcReport] = useState<ErcReport | null>(null);
  const [simulation, setSimulation] = useState<SimulationResult | null>(null);
  const [xrayArtifacts, setXrayArtifacts] = useState<XRayArtifact[]>([]);
  const [timingsMs, setTimingsMs] = useState<Record<string, number>>({});

  const [leftTab, setLeftTab] = useState<LeftTab>("asc");
  const [uiAnalysis, setUiAnalysis] = useState<UiAnalysisTab>("op");
  const [acConfig, setAcConfig] = useState<AcSweepConfig>({
    f_start_hz: 1,
    f_stop_hz: 1e6,
    pts_per_decade: 50,
  });
  const [bleedFloatingAc, setBleedFloatingAc] = useState(false);
  const [pipelineMode, setPipelineMode] = useState<PipelineMode>("dl_hybrid");

  const [toolMode, setToolMode] = useState<ToolMode>("probe");
  const [addPartType, setAddPartType] = useState<AddablePartType>("resistor");
  const [traces, setTraces] = useState<ProbeTrace[]>([]);
  const [showDcLabels, setShowDcLabels] = useState(false);
  const [editTarget, setEditTarget] = useState<EditTarget>(null);
  const [ercDrawerOpen, setErcDrawerOpen] = useState(false);
  const [hoverText, setHoverText] = useState(
    "Upload a hand-drawn circuit sketch or choose a sample to begin."
  );
  const [busy, setBusy] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [draggingFile, setDraggingFile] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const reqSeqRef = useRef(0);

  const ngspiceLabel = useMemo(() => {
    const raw = health?.ngspice_version?.trim();
    if (!raw || raw.startsWith("unavailable") || raw === "unreachable") {
      return "ngspice";
    }
    return raw.split(":")[0].trim();
  }, [health]);

  const effectiveAnalysisMode: AnalysisMode = uiAnalysis === "ac" ? "both" : "op";

  useEffect(() => {
    let active = true;
    apiClient
      .health()
      .then((h) => {
        if (active) setHealth(h);
      })
      .catch(() => {
        if (active) {
          setHealth({
            status: "degraded",
            ngspice_version: "unreachable",
            onnx_providers: [],
            models_loaded: false,
            manifest_version: null,
          });
        }
      });
    apiClient
      .listSamples()
      .then((s) => {
        if (active) setSamples(s);
      })
      .catch(() => {
        if (active) setSamples([]);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (activeImage?.objectUrl) {
        URL.revokeObjectURL(activeImage.objectUrl);
      }
    };
  }, [activeImage]);

  const runSimulationOnIr = useCallback(
    async (
      targetIr: CircuitIR,
      modeOverride?: UiAnalysisTab,
      bleedOverride?: boolean,
      acOverride?: AcSweepConfig
    ) => {
      const uiMode = modeOverride ?? uiAnalysis;
      const backendMode: AnalysisMode = uiMode === "ac" ? "both" : "op";
      const bleed = bleedOverride ?? bleedFloatingAc;
      const acCfg = acOverride ?? acConfig;
      const seq = ++reqSeqRef.current;

      setBusy(true);
      setErrorBanner(null);
      try {
        const sim = await apiClient.simulate(targetIr, {
          analysisMode: backendMode,
          acConfig: acCfg,
          bleedFloatingAc: bleed,
        });
        if (seq !== reqSeqRef.current) {
          return;
        }
        const nextIr = sim.circuit_ir ?? targetIr;
        setIr(nextIr);
        setSimulation(sim);
        setErcReport(sim.erc_report);
        if (uiMode === "ac") {
          setTraces((prev) => {
            const validPrev = prev.filter((t) =>
              t.kind === "voltage"
                ? Boolean(sim.ac_sweep?.node_traces[t.key])
                : Boolean(sim.ac_sweep?.branch_traces[t.key])
            );
            return validPrev.length > 0 ? validPrev : pickDefaultTraces(nextIr, sim);
          });
        }
      } catch (err) {
        if (seq !== reqSeqRef.current) {
          return;
        }
        setErrorBanner(err instanceof Error ? err.message : String(err));
      } finally {
        if (seq === reqSeqRef.current) {
          setBusy(false);
        }
      }
    },
    [uiAnalysis, bleedFloatingAc, acConfig]
  );

  const runParseAndSimulate = useCallback(
    async (
      blob: Blob,
      filename: string,
      opts: { mode?: PipelineMode; uiMode?: UiAnalysisTab } = {}
    ) => {
      const pMode = opts.mode ?? pipelineMode;
      const uMode = opts.uiMode ?? uiAnalysis;
      const backendMode: AnalysisMode = uMode === "ac" ? "both" : "op";
      const seq = ++reqSeqRef.current;

      setBusy(true);
      setErrorBanner(null);
      try {
        const res = await apiClient.parseAndSimulate(blob, filename, {
          pipelineMode: pMode,
          includeXray: true,
          analysisMode: backendMode,
          acConfig,
          bleedFloatingAc,
        });
        if (seq !== reqSeqRef.current) {
          return;
        }
        const nextIr = res.simulation.circuit_ir ?? res.parse.circuit_ir;
        setPast([]);
        setFuture([]);
        setIr(nextIr);
        setXrayArtifacts(res.parse.xray_artifacts);
        setTimingsMs(res.parse.timings_ms);
        setSimulation(res.simulation);
        setErcReport(res.simulation.erc_report);
        setTraces(pickDefaultTraces(nextIr, res.simulation));
        setHoverText(
          `Parsed '${filename}' (${nextIr.components.length} parts, ${nextIr.nets.length} nets). Left-click wire to plot V(net), right-click to edit.`
        );
      } catch (err) {
        if (seq !== reqSeqRef.current) {
          return;
        }
        setErrorBanner(err instanceof Error ? err.message : String(err));
      } finally {
        if (seq === reqSeqRef.current) {
          setBusy(false);
        }
      }
    },
    [pipelineMode, uiAnalysis, acConfig, bleedFloatingAc]
  );

  const handleUploadFile = async (file: File) => {
    if (file.name.toLowerCase().endsWith(".json")) {
      try {
        const parsed = JSON.parse(await file.text()) as CircuitIR;
        setActiveImage(null);
        setTraces([]);
        setPast([]);
        setFuture([]);
        setXrayArtifacts([]);
        setTimingsMs({});
        setIr(parsed);
        await runSimulationOnIr(parsed);
      } catch (err) {
        setErrorBanner(`Invalid CircuitIR JSON: ${err instanceof Error ? err.message : String(err)}`);
      }
      return;
    }

    const objectUrl =
      typeof URL.createObjectURL === "function" ? URL.createObjectURL(file) : null;
    setActiveImage({ blob: file, filename: file.name, objectUrl });
    await runParseAndSimulate(file, file.name);
  };

  const handleSelectSample = async (sample: SampleEntry) => {
    setBusy(true);
    setErrorBanner(null);
    try {
      const blob = await apiClient.fetchSampleBlob(sample);
      const objectUrl =
        typeof URL.createObjectURL === "function" ? URL.createObjectURL(blob) : null;
      setActiveImage({ blob, filename: `${sample.id}.png`, objectUrl });
      const nextUiMode: UiAnalysisTab = sample.recommended_analysis === "ac" ? "ac" : "op";
      setUiAnalysis(nextUiMode);
      await runParseAndSimulate(blob, `${sample.id}.png`, { uiMode: nextUiMode });
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  const commitIrEdit = useCallback(
    async (nextIr: CircuitIR) => {
      setPast((prev) => [...prev.slice(-24), ir]);
      setFuture([]);
      setIr(nextIr);
      await runSimulationOnIr(nextIr);
    },
    [ir, runSimulationOnIr]
  );

  const handleUndo = async () => {
    if (past.length === 0) return;
    const previous = past[past.length - 1];
    setPast((prev) => prev.slice(0, -1));
    setFuture((prev) => [ir, ...prev]);
    setIr(previous);
    await runSimulationOnIr(previous);
  };

  const handleRedo = async () => {
    if (future.length === 0) return;
    const next = future[0];
    setFuture((prev) => prev.slice(1));
    setPast((prev) => [...prev, ir]);
    setIr(next);
    await runSimulationOnIr(next);
  };

  const handleMoveComponent = async (compId: string, gx: number, gy: number) => {
    const nextIr = structuredClone(ir);
    const comp = nextIr.components.find((c) => c.id === compId);
    if (!comp) return;
    comp.schematic_layout.gx = gx;
    comp.schematic_layout.gy = gy;
    if (comp.provenance === "detected") {
      comp.provenance = "user_edited";
    }
    await commitIrEdit(nextIr);
  };

  const handleAddComponent = async (partType: AddablePartType, gx: number, gy: number) => {
    const nextIr = addPartToIr(ir, partType, gx, gy);
    const added = nextIr.components[nextIr.components.length - 1];
    setToolMode("probe");
    await commitIrEdit(nextIr);
    if (added && partType !== "gnd") {
      setEditTarget({ kind: "component", compId: added.id });
    }
  };

  const handleConnectPins = async (source: PinTarget, target: WireConnectTarget) => {
    let nextIr = structuredClone(ir);
    if (target.kind === "net") {
      if (source.netId && source.netId !== target.netId) {
        nextIr = mergeNets(nextIr, target.netId, source.netId);
      } else {
        nextIr = connectPinToNet(nextIr, source.compId, source.slot, target.netId);
      }
    } else {
      if (source.netId && target.netId) {
        nextIr = mergeNets(nextIr, source.netId, target.netId);
      } else if (source.netId) {
        nextIr = connectPinToNet(nextIr, target.compId, target.slot, source.netId);
      } else if (target.netId) {
        nextIr = connectPinToNet(nextIr, source.compId, source.slot, target.netId);
      } else {
        const freshNet = nextUniqueNetId(nextIr);
        nextIr = connectPinToNet(nextIr, source.compId, source.slot, freshNet);
        nextIr = connectPinToNet(nextIr, target.compId, target.slot, freshNet);
      }
    }
    await commitIrEdit(nextIr);
  };

  const handleToggleNetProbe = (netId: string) => {
    setTraces((prev) => {
      const exists = prev.some((t) => t.kind === "voltage" && t.key === netId);
      if (exists) {
        return prev.filter((t) => !(t.kind === "voltage" && t.key === netId));
      }
      const net = ir.nets.find((n) => n.id === netId);
      const color = TRACE_PALETTE[prev.length % TRACE_PALETTE.length];
      return [
        ...prev,
        { kind: "voltage", key: netId, label: `V(${net?.label || netId})`, color },
      ];
    });
  };

  const handleToggleComponentProbe = (compRefdes: string) => {
    setTraces((prev) => {
      const exists = prev.some((t) => t.kind === "current" && t.key === compRefdes);
      if (exists) {
        return prev.filter((t) => !(t.kind === "current" && t.key === compRefdes));
      }
      const color = TRACE_PALETTE[prev.length % TRACE_PALETTE.length];
      return [
        ...prev,
        { kind: "current", key: compRefdes, label: `I(${compRefdes})`, color },
      ];
    });
  };

  const handleExportCir = async () => {
    try {
      const res = await apiClient.exportNetlist(ir, {
        analysisMode: effectiveAnalysisMode,
        acConfig,
        bleedFloatingAc,
      });
      setErcReport(res.erc_report);
      if (!res.erc_report.passed || !res.netlist) {
        setErcDrawerOpen(true);
        return;
      }
      downloadBlob(res.netlist, res.filename, "text/plain;charset=utf-8");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExportJson = () => {
    downloadBlob(JSON.stringify(ir, null, 2), "ink2sim_circuit_ir.json", "application/json");
  };

  const handleExportSvg = () => {
    if (!svgRef.current) return;
    const xml = serializeSchematicSvg(svgRef.current);
    downloadBlob(xml, "ink2sim_schematic.svg", "image/svg+xml;charset=utf-8");
  };

  const traceColors = useMemo(() => {
    const map: Record<string, string> = {};
    for (const t of traces) {
      map[`${t.kind === "voltage" ? "V" : "I"}:${t.key}`] = t.color;
    }
    return map;
  }, [traces]);

  const probedNets = useMemo(
    () => traces.filter((t) => t.kind === "voltage").map((t) => t.key),
    [traces]
  );
  const probedComponents = useMemo(
    () => traces.filter((t) => t.kind === "current").map((t) => t.key),
    [traces]
  );

  return (
    <div
      className="workbench-root"
      onDragOver={(e) => {
        e.preventDefault();
        setDraggingFile(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDraggingFile(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDraggingFile(false);
        const file = e.dataTransfer.files?.[0];
        if (file) {
          void handleUploadFile(file);
        }
      }}
    >
      {draggingFile && (
        <div className="drop-overlay">Drop hand-drawn circuit sketch or CircuitIR JSON</div>
      )}

      <Toolbar
        health={health}
        samples={samples}
        busy={busy}
        uiAnalysis={uiAnalysis}
        acConfig={acConfig}
        toolMode={toolMode}
        addPartType={addPartType}
        pipelineMode={pipelineMode}
        canUndo={past.length > 0}
        canRedo={future.length > 0}
        onUploadFile={(f) => void handleUploadFile(f)}
        onSelectSample={(s) => void handleSelectSample(s)}
        onRun={() => void runSimulationOnIr(ir)}
        onChangeUiAnalysis={(mode) => {
          setUiAnalysis(mode);
          if (ir.components.length > 0) {
            void runSimulationOnIr(ir, mode);
          }
        }}
        onChangeAcConfig={(cfg) => {
          setAcConfig(cfg);
          if (uiAnalysis === "ac" && ir.components.length > 0) {
            void runSimulationOnIr(ir, "ac", undefined, cfg);
          }
        }}
        onChangeToolMode={setToolMode}
        onSelectAddPart={(part) => {
          setAddPartType(part);
          setToolMode("add");
        }}
        onUndo={() => void handleUndo()}
        onRedo={() => void handleRedo()}
        onChangePipelineMode={(mode) => {
          setPipelineMode(mode);
          if (activeImage) {
            void runParseAndSimulate(activeImage.blob, activeImage.filename, { mode });
          }
        }}
        onExportCir={() => void handleExportCir()}
        onExportJson={handleExportJson}
        onExportSvg={handleExportSvg}
      />

      {errorBanner && (
        <div
          role="alert"
          style={{
            background: "#fee2e2",
            color: "#991b1b",
            borderBottom: "1px solid #fca5a5",
            padding: "5px 12px",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            fontSize: 12,
          }}
        >
          <span>{errorBanner}</span>
          <button type="button" className="lt-btn" onClick={() => setErrorBanner(null)}>
            Dismiss
          </button>
        </div>
      )}

      <main className="workbench-main">
        {/* Left Pane: Tabbed Visual Echo & IPPR/DL X-Ray */}
        <section className="pane-left">
          <div className="tab-strip">
            <div className="tab-list" role="tablist">
              {(
                [
                  ["asc", "circuit.asc"],
                  ["overlay", "sketch_overlay.png"],
                  ["xray", "ip_vs_dl_xray"],
                  ["cir", "netlist.cir"],
                ] as const
              ).map(([tabKey, label]) => (
                <button
                  key={tabKey}
                  type="button"
                  role="tab"
                  aria-selected={leftTab === tabKey}
                  className={`tab-btn ${leftTab === tabKey ? "active" : ""}`}
                  onClick={() => setLeftTab(tabKey)}
                >
                  {label}
                </button>
              ))}
            </div>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "#475569" }}>
              {ir.components.length} parts · {ir.nets.length} nets
            </span>
          </div>

          <div className="tab-content">
            {leftTab === "asc" && (
              <SchematicCanvas
                ir={ir}
                toolMode={toolMode}
                addPartType={addPartType}
                probedNets={probedNets}
                probedComponents={probedComponents}
                traceColors={traceColors}
                dcOp={simulation?.dc_op ?? null}
                showDcLabels={showDcLabels}
                ercReport={ercReport}
                onToggleNetProbe={handleToggleNetProbe}
                onToggleComponentProbe={handleToggleComponentProbe}
                onHoverInfo={(info: HoverInfo) => setHoverText(info.text)}
                onMoveComponent={(id, gx, gy) => void handleMoveComponent(id, gx, gy)}
                onAddComponent={(t, gx, gy) => void handleAddComponent(t, gx, gy)}
                onConnectPins={(s, t) => void handleConnectPins(s, t)}
                onDeleteComponent={(id) => void commitIrEdit(deleteComponentFromIr(ir, id))}
                onRightClickComponent={(id) => setEditTarget({ kind: "component", compId: id })}
                onRightClickNet={(id) => setEditTarget({ kind: "net", netId: id })}
                onRightClickDiagnostic={() => setErcDrawerOpen(true)}
                svgRef={svgRef}
              />
            )}

            {leftTab === "overlay" && (
              <SketchOverlay
                ir={ir}
                xrayArtifacts={xrayArtifacts}
                ercReport={ercReport}
                fallbackImageUrl={activeImage?.objectUrl ?? null}
              />
            )}

            {leftTab === "xray" && (
              <IpVsDlXray
                xrayArtifacts={xrayArtifacts}
                timingsMs={timingsMs}
                pipelineMode={pipelineMode}
                health={health}
              />
            )}

            {leftTab === "cir" && (
              <NetlistViewer
                simulation={simulation}
                ngspiceVersion={ngspiceLabel}
                onDownloadCir={() => void handleExportCir()}
              />
            )}
          </div>
        </section>

        {/* Right Pane: Pure Black Oscilloscope / Bode Plotter / DC Table */}
        <WaveformPane
          analysisMode={uiAnalysis}
          simulation={simulation}
          ir={ir}
          ngspiceVersion={ngspiceLabel}
          traces={traces}
          showDcLabels={showDcLabels}
          onToggleDcLabels={() => setShowDcLabels((v) => !v)}
          onToggleNetProbe={handleToggleNetProbe}
          onToggleComponentProbe={handleToggleComponentProbe}
          onRemoveTrace={(tr) =>
            setTraces((prev) =>
              prev.filter((item) => !(item.kind === tr.kind && item.key === tr.key))
            )
          }
          onOpenErc={() => setErcDrawerOpen(true)}
        />
      </main>

      <StatusBar
        hoverText={hoverText}
        ercReport={ercReport}
        onClickErcPill={() => setErcDrawerOpen((o) => !o)}
      />

      <EditModal
        target={editTarget}
        ir={ir}
        onSaveIr={(nextIr) => void commitIrEdit(nextIr)}
        onClose={() => setEditTarget(null)}
      />

      <ErcDrawer
        open={ercDrawerOpen}
        ercReport={ercReport}
        ir={ir}
        analysisMode={effectiveAnalysisMode}
        bleedFloatingAc={bleedFloatingAc}
        onClose={() => setErcDrawerOpen(false)}
        onQuickFixGround={(netId) => void commitIrEdit(setGroundNetOnIr(ir, netId))}
        onQuickFixAcStimulus={(compId) =>
          void commitIrEdit(setSourceAcStimulus(ir, compId, 1, 0))
        }
        onToggleBleedAc={(enabled) => {
          setBleedFloatingAc(enabled);
          void runSimulationOnIr(ir, uiAnalysis, enabled);
        }}
        onInspectComponent={(compId) => {
          setErcDrawerOpen(false);
          setEditTarget({ kind: "component", compId });
        }}
      />
    </div>
  );
}
