import { describe, expect, test } from "vitest";
import {
  CircuitIR,
  ComponentNode,
  PIN_REGISTRY,
  pinGridAnchor,
} from "../types/circuit";
import {
  addPartToIr,
  connectPinToNet,
  convertUnsupportedComponent,
  deleteComponentFromIr,
  flipComponentPolarity,
  mergeNets,
  renameNetLabel,
  rotateComponent90,
  setGroundNetOnIr,
  setSourceAcStimulus,
} from "./siUnits";

function makeSampleIr(): CircuitIR {
  return {
    schema_version: "1.0",
    image_size: [1024, 768],
    components: [
      {
        id: "V1",
        type: "vdc",
        refdes: "V1",
        sketch_geometry: {
          bbox: [100, 120, 180, 260],
          port_coords: [
            [140, 120],
            [140, 260],
          ],
          confidence: 0.94,
        },
        schematic_layout: { gx: 2, gy: 3, orientation_deg: 90 },
        pins: [
          { slot: "pos", net_id: "N1", confidence: 1 },
          { slot: "neg", net_id: "N2", confidence: 1 },
        ],
        params: {
          value_si: null,
          display_value: "5V",
          dc_value_si: 5,
          ac_mag_si: null,
          ac_phase_deg: 0,
          freq_hz: null,
          polarity_explicit: true,
          raw_ocr: "5V",
          ocr_confidence: 0.95,
        },
        provenance: "detected",
      },
      {
        id: "U1",
        type: "unsupported_symbol",
        refdes: "U1",
        sketch_geometry: {
          bbox: [300, 140, 380, 200],
          port_coords: [],
          confidence: 0.88,
        },
        schematic_layout: { gx: 5, gy: 3, orientation_deg: 0 },
        pins: [],
        params: {
          value_si: null,
          display_value: null,
          dc_value_si: null,
          ac_mag_si: null,
          ac_phase_deg: 0,
          freq_hz: null,
          polarity_explicit: false,
          raw_ocr: null,
          ocr_confidence: null,
        },
        provenance: "detected",
      },
    ],
    nets: [
      {
        id: "N1",
        label: null,
        is_ground: false,
        sketch_wire_pixels_ref: "cc_1",
        schematic_polylines: [],
      },
      {
        id: "N2",
        label: null,
        is_ground: false,
        sketch_wire_pixels_ref: "cc_2",
        schematic_polylines: [],
      },
    ],
    unresolved_texts: [],
    diagnostics: [],
  };
}

describe("pinGridAnchor and immutable CircuitIR mutations", () => {
  test("pinGridAnchor matches Python domain/layout.py for 0/90/180/270 rotations", () => {
    const mkComp = (
      type: ComponentNode["type"],
      orientation_deg: 0 | 90 | 180 | 270
    ): ComponentNode => ({
      id: "C",
      type,
      refdes: "C",
      sketch_geometry: null,
      schematic_layout: { gx: 4, gy: 5, orientation_deg },
      pins: PIN_REGISTRY[type].pin_slots.map((slot) => ({
        slot,
        net_id: null,
        confidence: 1,
      })),
      params: {
        value_si: null,
        display_value: null,
        dc_value_si: null,
        ac_mag_si: null,
        ac_phase_deg: 0,
        freq_hz: null,
        polarity_explicit: false,
        raw_ocr: null,
        ocr_confidence: null,
      },
      provenance: "user_added",
    });

    // 2-pin resistor: base (-1, 0) & (1, 0)
    expect(pinGridAnchor(mkComp("resistor", 0), "p0")).toEqual([3, 5]);
    expect(pinGridAnchor(mkComp("resistor", 0), "p1")).toEqual([5, 5]);
    expect(pinGridAnchor(mkComp("resistor", 90), "p0")).toEqual([4, 4]);
    expect(pinGridAnchor(mkComp("resistor", 90), "p1")).toEqual([4, 6]);
    expect(pinGridAnchor(mkComp("resistor", 180), "p0")).toEqual([5, 5]);
    expect(pinGridAnchor(mkComp("resistor", 180), "p1")).toEqual([3, 5]);
    expect(pinGridAnchor(mkComp("resistor", 270), "p0")).toEqual([4, 6]);
    expect(pinGridAnchor(mkComp("resistor", 270), "p1")).toEqual([4, 4]);

    // 1-pin gnd: base (0, -1)
    expect(pinGridAnchor(mkComp("gnd", 0), "p0")).toEqual([4, 4]);
    expect(pinGridAnchor(mkComp("gnd", 90), "p0")).toEqual([5, 5]);
    expect(pinGridAnchor(mkComp("gnd", 180), "p0")).toEqual([4, 6]);
    expect(pinGridAnchor(mkComp("gnd", 270), "p0")).toEqual([3, 5]);
  });

  test("flipComponentPolarity swaps pin bindings and rotates 180° without mutating sketch_geometry", () => {
    const ir = makeSampleIr();
    const origGeom = structuredClone(ir.components[0].sketch_geometry);
    const next = flipComponentPolarity(ir, "V1");

    expect(ir.components[0].pins[0].net_id).toBe("N1");
    expect(next.components[0].pins[0].net_id).toBe("N2");
    expect(next.components[0].pins[1].net_id).toBe("N1");
    expect(next.components[0].schematic_layout.orientation_deg).toBe(270);
    expect(next.components[0].params.polarity_explicit).toBe(true);
    expect(next.components[0].sketch_geometry).toEqual(origGeom);
  });

  test("setGroundNetOnIr merges target net to '0' and attaches a gnd symbol if absent", () => {
    const ir = makeSampleIr();
    const next = setGroundNetOnIr(ir, "N2");
    expect(next.nets.some((n) => n.id === "0" && n.is_ground)).toBe(true);
    expect(next.nets.some((n) => n.id === "N2")).toBe(false);
    expect(next.components.find((c) => c.id === "V1")?.pins[1].net_id).toBe("0");
    const gnd = next.components.find((c) => c.type === "gnd");
    expect(gnd).toBeDefined();
    expect(gnd?.pins[0].net_id).toBe("0");
    expect(gnd?.sketch_geometry).toBeNull();
  });

  test("convertUnsupportedComponent replaces type, generates registry pins, and clears unsupported state", () => {
    const ir = makeSampleIr();
    const origGeom = structuredClone(ir.components[1].sketch_geometry);
    const next = convertUnsupportedComponent(ir, "U1", "resistor");
    const converted = next.components.find((c) => c.id === "U1");
    expect(converted?.type).toBe("resistor");
    expect(converted?.pins.map((p) => p.slot)).toEqual(["p0", "p1"]);
    expect(converted?.sketch_geometry).toEqual(origGeom);
    expect(converted?.provenance).toBe("user_edited");
  });

  test("addPartToIr, connectPinToNet, mergeNets, rotateComponent90, setSourceAcStimulus, renameNetLabel, deleteComponentFromIr stay immutable", () => {
    let ir = makeSampleIr();
    ir = addPartToIr(ir, "resistor", 8, 4);
    const added = ir.components.find((c) => c.type === "resistor");
    expect(added).toBeDefined();
    expect(added?.sketch_geometry).toBeNull();
    expect(added?.provenance).toBe("user_added");

    ir = connectPinToNet(ir, added!.id, "p0", "N1");
    expect(ir.components.find((c) => c.id === added!.id)?.pins[0].net_id).toBe("N1");

    ir = rotateComponent90(ir, added!.id);
    expect(ir.components.find((c) => c.id === added!.id)?.schematic_layout.orientation_deg).toBe(90);

    ir = setSourceAcStimulus(ir, "V1", 1, 0);
    expect(ir.components.find((c) => c.id === "V1")?.params.ac_mag_si).toBe(1);

    ir = renameNetLabel(ir, "N1", "VIN");
    expect(ir.nets.find((n) => n.id === "N1")?.label).toBe("VIN");

    ir = mergeNets(ir, "N1", "N2");
    expect(ir.nets.some((n) => n.id === "N2")).toBe(false);

    ir = deleteComponentFromIr(ir, added!.id);
    expect(ir.components.some((c) => c.id === added!.id)).toBe(false);
  });
});
