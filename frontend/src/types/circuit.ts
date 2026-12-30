export type ComponentType =
  | "resistor"
  | "inductor"
  | "capacitor"
  | "vdc"
  | "vac"
  | "idc"
  | "iac"
  | "gnd"
  | "text"
  | "junction"
  | "crossover"
  | "unsupported_symbol";

export type OrientationDeg = 0 | 90 | 180 | 270;
export type AnalysisMode = "op" | "ac" | "both";
export type PipelineMode = "dl_hybrid" | "ip_baseline";
export type CrossingMode = "180deg" | "twopass" | "off";
export type AssocMode = "hungarian3" | "nearest";

export type ToolMode = "probe" | "add" | "wire" | "label" | "delete";

export type AddablePartType =
  | "gnd"
  | "resistor"
  | "capacitor"
  | "inductor"
  | "vdc"
  | "vac"
  | "idc"
  | "iac";

export interface SymbolSpec {
  class_id: number;
  role:
    | "component"
    | "source"
    | "ground"
    | "text"
    | "junction"
    | "crossover"
    | "unsupported";
  pin_slots: readonly string[];
  polarized: boolean;
  spice_prefix: string | null;
  allowed_units: readonly string[];
  v1_simulatable: boolean;
}

export const PIN_REGISTRY: Record<ComponentType, SymbolSpec> = {
  resistor: {
    class_id: 0,
    role: "component",
    pin_slots: ["p0", "p1"],
    polarized: false,
    spice_prefix: "R",
    allowed_units: ["Ω", "ohm", "R"],
    v1_simulatable: true,
  },
  inductor: {
    class_id: 1,
    role: "component",
    pin_slots: ["p0", "p1"],
    polarized: false,
    spice_prefix: "L",
    allowed_units: ["H"],
    v1_simulatable: true,
  },
  capacitor: {
    class_id: 2,
    role: "component",
    pin_slots: ["p0", "p1"],
    polarized: false,
    spice_prefix: "C",
    allowed_units: ["F"],
    v1_simulatable: true,
  },
  vdc: {
    class_id: 3,
    role: "source",
    pin_slots: ["pos", "neg"],
    polarized: true,
    spice_prefix: "V",
    allowed_units: ["V"],
    v1_simulatable: true,
  },
  vac: {
    class_id: 4,
    role: "source",
    pin_slots: ["p0", "p1"],
    polarized: false,
    spice_prefix: "V",
    allowed_units: ["V", "Hz", "deg"],
    v1_simulatable: true,
  },
  idc: {
    class_id: 5,
    role: "source",
    pin_slots: ["tail", "head"],
    polarized: true,
    spice_prefix: "I",
    allowed_units: ["A"],
    v1_simulatable: true,
  },
  iac: {
    class_id: 6,
    role: "source",
    pin_slots: ["tail", "head"],
    polarized: true,
    spice_prefix: "I",
    allowed_units: ["A", "Hz", "deg"],
    v1_simulatable: true,
  },
  gnd: {
    class_id: 7,
    role: "ground",
    pin_slots: ["p0"],
    polarized: false,
    spice_prefix: null,
    allowed_units: [],
    v1_simulatable: true,
  },
  text: {
    class_id: 8,
    role: "text",
    pin_slots: [],
    polarized: false,
    spice_prefix: null,
    allowed_units: [],
    v1_simulatable: false,
  },
  junction: {
    class_id: 9,
    role: "junction",
    pin_slots: [],
    polarized: false,
    spice_prefix: null,
    allowed_units: [],
    v1_simulatable: false,
  },
  crossover: {
    class_id: 10,
    role: "crossover",
    pin_slots: [],
    polarized: false,
    spice_prefix: null,
    allowed_units: [],
    v1_simulatable: false,
  },
  unsupported_symbol: {
    class_id: 11,
    role: "unsupported",
    pin_slots: [],
    polarized: false,
    spice_prefix: null,
    allowed_units: [],
    v1_simulatable: false,
  },
};

export interface SketchGeometry {
  bbox: [number, number, number, number];
  port_coords: [number, number][];
  confidence: number;
}

export interface SchematicPlacement {
  gx: number;
  gy: number;
  orientation_deg: OrientationDeg;
}

export interface PinBinding {
  slot: string;
  net_id: string | null;
  confidence: number;
}

export interface ComponentParams {
  value_si: number | null;
  display_value: string | null;
  dc_value_si: number | null;
  ac_mag_si: number | null;
  ac_phase_deg: number;
  freq_hz: number | null;
  polarity_explicit: boolean;
  raw_ocr: string | null;
  ocr_confidence: number | null;
}

export interface ComponentNode {
  id: string;
  type: ComponentType;
  refdes: string;
  sketch_geometry: SketchGeometry | null;
  schematic_layout: SchematicPlacement;
  pins: PinBinding[];
  params: ComponentParams;
  provenance: "detected" | "user_added" | "user_edited";
}

export interface NetNode {
  id: string;
  label: string | null;
  is_ground: boolean;
  sketch_wire_pixels_ref: string | null;
  schematic_polylines: [number, number][][];
}

export interface TextDetection {
  raw_text: string;
  bbox: [number, number, number, number];
  confidence: number;
}

export interface ErcDiagnostic {
  code: string;
  severity: "error" | "warning";
  message: string;
  component_ids: string[];
  net_ids: string[];
  bbox: [number, number, number, number] | null;
}

export interface ErcReport {
  passed: boolean;
  suggested_ground_net_id: string | null;
  diagnostics: ErcDiagnostic[];
}

export interface CircuitIR {
  schema_version: "1.0";
  image_size: [number, number];
  components: ComponentNode[];
  nets: NetNode[];
  unresolved_texts: TextDetection[];
  diagnostics: ErcDiagnostic[];
}

export interface AcSweepConfig {
  f_start_hz: number;
  f_stop_hz: number;
  pts_per_decade: number;
}

export interface DcOpResult {
  node_voltages: Record<string, number>;
  branch_currents: Record<string, number>;
  element_powers: Record<string, number>;
}

export interface AcTrace {
  mag_db: number[];
  phase_deg: number[];
  cutoff_hz: number[];
}

export interface AcSweepResult {
  freq_hz: number[];
  node_traces: Record<string, AcTrace>;
  branch_traces: Record<string, AcTrace>;
}

export interface SimulationResult {
  converged: boolean;
  erc_report: ErcReport;
  netlist: string;
  dc_op: DcOpResult | null;
  ac_sweep: AcSweepResult | null;
  ngspice_log: string;
  error_code: string | null;
  injected_bleed_nodes: string[];
  refdes_to_id: Record<string, string>;
  elapsed_ms: number;
  circuit_ir: CircuitIR | null;
}

export interface XRayArtifact {
  name: string;
  stage: string;
  image_b64: string;
  width: number;
  height: number;
  metadata: Record<string, unknown>;
}

export interface ParseResult {
  circuit_ir: CircuitIR;
  erc_report: ErcReport;
  xray_artifacts: XRayArtifact[];
  timings_ms: Record<string, number>;
}

export interface ParseAndSimulateResponse {
  parse: ParseResult;
  simulation: SimulationResult;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  ngspice_version: string;
  onnx_providers: string[];
  models_loaded: boolean;
  manifest_version: string | null;
}

export interface SampleEntry {
  id: string;
  title: string;
  description: string;
  category: "dc" | "ac";
  recommended_analysis: "op" | "ac";
  image_url: string;
}

export interface LayoutResponse {
  circuit_ir: CircuitIR;
  erc_report: ErcReport;
}

export interface ExportNetlistResponse {
  netlist: string;
  erc_report: ErcReport;
  filename: string;
}

export interface ProbeTrace {
  kind: "voltage" | "current";
  key: string;
  label: string;
  color: string;
}

function rotateOffset(
  dx: number,
  dy: number,
  orientationDeg: OrientationDeg
): [number, number] {
  switch (orientationDeg) {
    case 0:
      return [dx, dy];
    case 90:
      return [-dy, dx];
    case 180:
      return [-dx, -dy];
    case 270:
      return [dy, -dx];
  }
}

/**
 * Exact TypeScript mirror of Python `ink2sim.domain.layout.pin_grid_anchor`.
 */
export function pinGridAnchor(
  comp: ComponentNode,
  slot: string
): [number, number] {
  const spec = PIN_REGISTRY[comp.type];
  const slotIndex = spec.pin_slots.indexOf(slot);
  if (slotIndex === -1) {
    throw new Error(
      `Pin slot '${slot}' is not valid for component type '${comp.type}'.`
    );
  }
  const pinCount = spec.pin_slots.length;
  let dx = 0;
  let dy = 0;
  if (pinCount === 1) {
    dx = 0;
    dy = -1;
  } else if (pinCount === 2) {
    dx = slotIndex === 0 ? -1 : 1;
    dy = 0;
  } else {
    throw new Error(`Unsupported pin count ${pinCount} for schematic layout.`);
  }
  const [rx, ry] = rotateOffset(dx, dy, comp.schematic_layout.orientation_deg);
  return [comp.schematic_layout.gx + rx, comp.schematic_layout.gy + ry];
}
