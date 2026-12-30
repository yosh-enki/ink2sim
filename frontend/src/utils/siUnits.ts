import {
  AddablePartType,
  CircuitIR,
  ComponentNode,
  ComponentParams,
  ComponentType,
  OrientationDeg,
  PIN_REGISTRY,
} from "../types/circuit";

const SI_MULTIPLIERS: Record<string, number> = {
  f: 1e-15,
  p: 1e-12,
  n: 1e-9,
  u: 1e-6,
  "µ": 1e-6,
  "μ": 1e-6,
  m: 1e-3,
  k: 1e3,
  K: 1e3,
  M: 1e6,
  meg: 1e6,
  Meg: 1e6,
  MEG: 1e6,
  G: 1e9,
  T: 1e12,
};

const UNIT_PATTERN = /^(?:Ω|ohm|ohms|R|F|H|V|A|Hz|hz|deg|°)?$/i;

export interface ParseValueOptions {
  allowZeroOrNegative?: boolean;
}

/**
 * Parse engineering SI notation (e.g., "10k", "100nF", "4.7µH", "1Meg") into a finite SI number.
 * Returns null on invalid, NaN, infinite, or (by default) non-positive inputs.
 */
export function parseEngineeringValue(
  raw: string,
  options: ParseValueOptions = {}
): number | null {
  const trimmed = raw.trim().replace(/\s+/g, "");
  if (!trimmed) {
    return null;
  }

  const match = trimmed.match(
    /^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(Meg|meg|MEG|[fpnuµμmkKMGT])?(.*)$/
  );
  if (!match) {
    return null;
  }

  const [, numPart, prefixPart, unitPart] = match;
  if (unitPart && !UNIT_PATTERN.test(unitPart)) {
    return null;
  }

  const base = Number(numPart);
  if (!Number.isFinite(base)) {
    return null;
  }

  let mult = 1;
  if (prefixPart) {
    // Handle e.g. "50mH" -> m = 1e-3, "1Meg" -> 1e6, "4.7M" -> 1e6
    const found = SI_MULTIPLIERS[prefixPart];
    if (found === undefined) {
      return null;
    }
    mult = found;
  }

  const value = base * mult;
  if (!Number.isFinite(value)) {
    return null;
  }
  if (!options.allowZeroOrNegative && value <= 0) {
    return null;
  }
  return value;
}

const FORMAT_SCALES: readonly { threshold: number; factor: number; prefix: string }[] = [
  { threshold: 1e9, factor: 1e9, prefix: "G" },
  { threshold: 1e6, factor: 1e6, prefix: "M" },
  { threshold: 1e3, factor: 1e3, prefix: "k" },
  { threshold: 1, factor: 1, prefix: "" },
  { threshold: 1e-3, factor: 1e-3, prefix: "m" },
  { threshold: 1e-6, factor: 1e-6, prefix: "µ" },
  { threshold: 1e-9, factor: 1e-9, prefix: "n" },
  { threshold: 1e-12, factor: 1e-12, prefix: "p" },
];

export function formatEngineeringValue(val: number, unit: string): string {
  if (!Number.isFinite(val)) {
    return `— ${unit}`.trim();
  }
  const absVal = Math.abs(val);
  if (absVal === 0) {
    return unit ? `0.00 ${unit}` : "0.00";
  }

  let chosen = FORMAT_SCALES[FORMAT_SCALES.length - 1];
  for (const scale of FORMAT_SCALES) {
    if (absVal >= scale.threshold * 0.999999) {
      chosen = scale;
      break;
    }
  }
  const scaled = val / chosen.factor;
  const digits = Math.abs(scaled) >= 100 ? 1 : 2;
  const suffix = `${chosen.prefix}${unit}`;
  return suffix ? `${scaled.toFixed(digits)} ${suffix}` : scaled.toFixed(digits);
}

const SPICE_SCALES: readonly { threshold: number; factor: number; prefix: string }[] = [
  { threshold: 1e9, factor: 1e9, prefix: "G" },
  { threshold: 1e6, factor: 1e6, prefix: "Meg" },
  { threshold: 1e3, factor: 1e3, prefix: "k" },
  { threshold: 1, factor: 1, prefix: "" },
  { threshold: 1e-3, factor: 1e-3, prefix: "m" },
  { threshold: 1e-6, factor: 1e-6, prefix: "u" },
  { threshold: 1e-9, factor: 1e-9, prefix: "n" },
  { threshold: 1e-12, factor: 1e-12, prefix: "p" },
];

export function formatSpiceValue(val: number): string {
  if (!Number.isFinite(val)) {
    return "";
  }
  const absVal = Math.abs(val);
  if (absVal === 0) {
    return "0";
  }
  let chosen = SPICE_SCALES[SPICE_SCALES.length - 1];
  for (const scale of SPICE_SCALES) {
    if (absVal >= scale.threshold * 0.999999) {
      chosen = scale;
      break;
    }
  }
  const scaled = Number((val / chosen.factor).toPrecision(4));
  return `${scaled}${chosen.prefix}`;
}

export function formatComponentDisplayValue(comp: ComponentNode): string {
  if (comp.type === "gnd") {
    return "";
  }
  if (comp.type === "unsupported_symbol") {
    return "?";
  }
  const p = comp.params;
  if (comp.type === "resistor") {
    return p.value_si !== null ? formatEngineeringValue(p.value_si, "Ω") : "? Ω";
  }
  if (comp.type === "capacitor") {
    return p.value_si !== null ? formatEngineeringValue(p.value_si, "F") : "? F";
  }
  if (comp.type === "inductor") {
    return p.value_si !== null ? formatEngineeringValue(p.value_si, "H") : "? H";
  }
  const unit = comp.type === "idc" || comp.type === "iac" ? "A" : "V";
  const parts: string[] = [];
  if (p.dc_value_si !== null) {
    parts.push(`DC ${formatEngineeringValue(p.dc_value_si, unit)}`);
  }
  if (p.ac_mag_si !== null) {
    parts.push(`AC ${formatEngineeringValue(p.ac_mag_si, unit)}`);
  }
  if (parts.length > 0) {
    return parts.join(" ");
  }
  return p.display_value ?? `? ${unit}`;
}

function cloneIr(ir: CircuitIR): CircuitIR {
  return structuredClone(ir);
}

function emptyParams(polarized: boolean): ComponentParams {
  return {
    value_si: null,
    display_value: null,
    dc_value_si: null,
    ac_mag_si: null,
    ac_phase_deg: 0,
    freq_hz: null,
    polarity_explicit: polarized,
    raw_ocr: null,
    ocr_confidence: null,
  };
}

function nextUniqueRefdes(ir: CircuitIR, type: ComponentType): string {
  const prefix =
    PIN_REGISTRY[type].spice_prefix ?? (type === "gnd" ? "GND" : "U");
  const used = new Set(
    ir.components.flatMap((c) => [c.id.toUpperCase(), c.refdes.toUpperCase()])
  );
  let idx = 1;
  while (used.has(`${prefix}${idx}`.toUpperCase())) {
    idx += 1;
  }
  return `${prefix}${idx}`;
}

export function nextUniqueNetId(ir: CircuitIR): string {
  const used = new Set(ir.nets.map((n) => n.id.toUpperCase()));
  let idx = 1;
  while (used.has(`N${idx}`)) {
    idx += 1;
  }
  return `N${idx}`;
}

export function createEmptyCircuitIr(): CircuitIR {
  return {
    schema_version: "1.0",
    image_size: [1024, 768],
    components: [],
    nets: [],
    unresolved_texts: [],
    diagnostics: [],
  };
}

export function addPartToIr(
  ir: CircuitIR,
  type: AddablePartType,
  gx: number,
  gy: number
): CircuitIR {
  const next = cloneIr(ir);
  const spec = PIN_REGISTRY[type];
  const refdes = nextUniqueRefdes(next, type);
  const pins = spec.pin_slots.map((slot) => ({
    slot,
    net_id: type === "gnd" ? "0" : null,
    confidence: 1.0,
  }));

  if (type === "gnd" && !next.nets.some((n) => n.id === "0")) {
    next.nets.push({
      id: "0",
      label: "GND",
      is_ground: true,
      sketch_wire_pixels_ref: null,
      schematic_polylines: [],
    });
  }

  next.components.push({
    id: refdes,
    type,
    refdes,
    sketch_geometry: null,
    schematic_layout: {
      gx: Math.round(gx),
      gy: Math.round(gy),
      orientation_deg: 0,
    },
    pins,
    params: emptyParams(spec.polarized),
    provenance: "user_added",
  });
  return next;
}

export function deleteComponentFromIr(ir: CircuitIR, compId: string): CircuitIR {
  const next = cloneIr(ir);
  next.components = next.components.filter((c) => c.id !== compId);
  const referenced = new Set<string>();
  for (const comp of next.components) {
    for (const pin of comp.pins) {
      if (pin.net_id) {
        referenced.add(pin.net_id);
      }
    }
  }
  next.nets = next.nets.filter((n) => referenced.has(n.id));
  return next;
}

export function connectPinToNet(
  ir: CircuitIR,
  compId: string,
  slot: string,
  netId: string | null
): CircuitIR {
  const next = cloneIr(ir);
  const comp = next.components.find((c) => c.id === compId);
  if (!comp) {
    return next;
  }
  const pin = comp.pins.find((p) => p.slot === slot);
  if (!pin) {
    return next;
  }
  pin.net_id = netId;
  if (comp.provenance === "detected") {
    comp.provenance = "user_edited";
  }
  if (netId && !next.nets.some((n) => n.id === netId)) {
    next.nets.push({
      id: netId,
      label: netId === "0" ? "GND" : null,
      is_ground: netId === "0",
      sketch_wire_pixels_ref: null,
      schematic_polylines: [],
    });
  }
  return next;
}

export function mergeNets(
  ir: CircuitIR,
  netIdA: string,
  netIdB: string
): CircuitIR {
  if (netIdA === netIdB) {
    return cloneIr(ir);
  }
  const next = cloneIr(ir);
  const keepId = netIdB === "0" ? "0" : netIdA;
  const dropId = keepId === netIdA ? netIdB : netIdA;

  for (const comp of next.components) {
    for (const pin of comp.pins) {
      if (pin.net_id === dropId) {
        pin.net_id = keepId;
      }
    }
  }

  const dropNet = next.nets.find((n) => n.id === dropId);
  let keepNet = next.nets.find((n) => n.id === keepId);
  if (!keepNet) {
    keepNet = {
      id: keepId,
      label: keepId === "0" ? "GND" : dropNet?.label ?? null,
      is_ground: keepId === "0",
      sketch_wire_pixels_ref: dropNet?.sketch_wire_pixels_ref ?? null,
      schematic_polylines: [],
    };
    next.nets.push(keepNet);
  } else {
    if (!keepNet.label && dropNet?.label) {
      keepNet.label = dropNet.label;
    }
    if (keepId === "0") {
      keepNet.is_ground = true;
    }
  }
  next.nets = next.nets.filter((n) => n.id !== dropId);
  return next;
}

export function flipComponentPolarity(ir: CircuitIR, compId: string): CircuitIR {
  const next = cloneIr(ir);
  const comp = next.components.find((c) => c.id === compId);
  if (!comp) {
    return next;
  }
  if (comp.pins.length === 2) {
    const tmp = comp.pins[0].net_id;
    comp.pins[0].net_id = comp.pins[1].net_id;
    comp.pins[1].net_id = tmp;
  }
  comp.schematic_layout.orientation_deg = (((comp.schematic_layout.orientation_deg + 180) %
    360) as OrientationDeg);
  comp.params.polarity_explicit = true;
  if (comp.provenance === "detected") {
    comp.provenance = "user_edited";
  }
  return next;
}

export function rotateComponent90(ir: CircuitIR, compId: string): CircuitIR {
  const next = cloneIr(ir);
  const comp = next.components.find((c) => c.id === compId);
  if (!comp) {
    return next;
  }
  comp.schematic_layout.orientation_deg = (((comp.schematic_layout.orientation_deg + 90) %
    360) as OrientationDeg);
  if (comp.provenance === "detected") {
    comp.provenance = "user_edited";
  }
  return next;
}

export function convertUnsupportedComponent(
  ir: CircuitIR,
  compId: string,
  targetType: AddablePartType
): CircuitIR {
  const next = cloneIr(ir);
  const comp = next.components.find((c) => c.id === compId);
  if (!comp) {
    return next;
  }
  const spec = PIN_REGISTRY[targetType];
  comp.type = targetType;
  comp.refdes = nextUniqueRefdes(next, targetType);
  comp.pins = spec.pin_slots.map((slot) => ({
    slot,
    net_id: targetType === "gnd" ? "0" : null,
    confidence: 1.0,
  }));
  comp.params = emptyParams(spec.polarized);
  comp.provenance = comp.provenance === "user_added" ? "user_added" : "user_edited";
  if (targetType === "gnd" && !next.nets.some((n) => n.id === "0")) {
    next.nets.push({
      id: "0",
      label: "GND",
      is_ground: true,
      sketch_wire_pixels_ref: null,
      schematic_polylines: [],
    });
  }
  return next;
}

export function setGroundNetOnIr(ir: CircuitIR, targetNetId: string): CircuitIR {
  let next = cloneIr(ir);
  if (!next.nets.some((n) => n.id === "0")) {
    next.nets.push({
      id: "0",
      label: "GND",
      is_ground: true,
      sketch_wire_pixels_ref: null,
      schematic_polylines: [],
    });
  }
  if (targetNetId !== "0") {
    next = mergeNets(next, "0", targetNetId);
  }
  const zeroNet = next.nets.find((n) => n.id === "0");
  if (zeroNet) {
    zeroNet.is_ground = true;
  }

  const hasGnd = next.components.some((c) => c.type === "gnd");
  if (!hasGnd) {
    const maxGy = next.components.reduce(
      (acc, c) => Math.max(acc, c.schematic_layout.gy),
      2
    );
    const avgGx =
      next.components.length > 0
        ? Math.round(
            next.components.reduce((acc, c) => acc + c.schematic_layout.gx, 0) /
              next.components.length
          )
        : 4;
    next = addPartToIr(next, "gnd", avgGx, maxGy + 2);
  }
  return next;
}

export function setSourceAcStimulus(
  ir: CircuitIR,
  compId: string,
  acMagSi: number,
  acPhaseDeg = 0
): CircuitIR {
  const next = cloneIr(ir);
  const comp = next.components.find((c) => c.id === compId);
  if (!comp) {
    return next;
  }
  comp.params.ac_mag_si = acMagSi;
  comp.params.ac_phase_deg = acPhaseDeg;
  if (comp.provenance === "detected") {
    comp.provenance = "user_edited";
  }
  return next;
}

export function renameNetLabel(
  ir: CircuitIR,
  netId: string,
  label: string
): CircuitIR {
  const next = cloneIr(ir);
  const net = next.nets.find((n) => n.id === netId);
  if (!net) {
    return next;
  }
  const cleaned = label.trim();
  net.label = cleaned ? cleaned : null;
  return next;
}
