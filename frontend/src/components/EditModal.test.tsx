import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { CircuitIR, ErcReport } from "../types/circuit";
import { EditModal } from "./EditModal";
import { ErcDrawer } from "./ErcDrawer";

function makeIr(): CircuitIR {
  return {
    schema_version: "1.0",
    image_size: [1024, 768],
    components: [
      {
        id: "R1",
        type: "resistor",
        refdes: "R1",
        sketch_geometry: {
          bbox: [10, 10, 90, 40],
          port_coords: [
            [10, 25],
            [90, 25],
          ],
          confidence: 0.9,
        },
        schematic_layout: { gx: 3, gy: 2, orientation_deg: 0 },
        pins: [
          { slot: "p0", net_id: "N1", confidence: 1 },
          { slot: "p1", net_id: "N2", confidence: 1 },
        ],
        params: {
          value_si: 1000,
          display_value: "1k",
          dc_value_si: null,
          ac_mag_si: null,
          ac_phase_deg: 0,
          freq_hz: null,
          polarity_explicit: false,
          raw_ocr: "1k",
          ocr_confidence: 0.95,
        },
        provenance: "detected",
      },
      {
        id: "V1",
        type: "vdc",
        refdes: "V1",
        sketch_geometry: null,
        schematic_layout: { gx: 1, gy: 3, orientation_deg: 90 },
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
          polarity_explicit: false,
          raw_ocr: "5V",
          ocr_confidence: 0.92,
        },
        provenance: "detected",
      },
      {
        id: "U1",
        type: "unsupported_symbol",
        refdes: "U1",
        sketch_geometry: {
          bbox: [200, 100, 260, 160],
          port_coords: [],
          confidence: 0.85,
        },
        schematic_layout: { gx: 6, gy: 3, orientation_deg: 0 },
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
      { id: "N1", label: null, is_ground: false, sketch_wire_pixels_ref: null, schematic_polylines: [] },
      { id: "N2", label: null, is_ground: false, sketch_wire_pixels_ref: null, schematic_polylines: [] },
    ],
    unresolved_texts: [],
    diagnostics: [],
  };
}

describe("EditModal and ErcDrawer", () => {
  test("edits resistor value using SI notation and rejects invalid/negative inputs without saving", () => {
    const onSave = vi.fn();
    const ir = makeIr();
    render(
      <EditModal
        target={{ kind: "component", compId: "R1" }}
        ir={ir}
        onSaveIr={onSave}
        onClose={vi.fn()}
      />
    );

    const valInput = screen.getByLabelText(/Value/i);
    fireEvent.change(valInput, { target: { value: "-5k" } });
    fireEvent.click(screen.getByRole("button", { name: /Save/i }));
    expect(onSave).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toBeInTheDocument();

    fireEvent.change(valInput, { target: { value: "10k" } });
    fireEvent.click(screen.getByRole("button", { name: /Save/i }));
    expect(onSave).toHaveBeenCalledTimes(1);
    const saved = onSave.mock.calls[0][0] as CircuitIR;
    const r1 = saved.components.find((c) => c.id === "R1")!;
    expect(r1.params.value_si).toBeCloseTo(10000);
    expect(r1.sketch_geometry).toEqual(ir.components[0].sketch_geometry);
  });

  test("flip polarity button swaps VDC pins and updates polarity_explicit", () => {
    const onSave = vi.fn();
    render(
      <EditModal
        target={{ kind: "component", compId: "V1" }}
        ir={makeIr()}
        onSaveIr={onSave}
        onClose={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /Flip \+\/-/i }));
    expect(onSave).toHaveBeenCalledTimes(1);
    const saved = onSave.mock.calls[0][0] as CircuitIR;
    const v1 = saved.components.find((c) => c.id === "V1")!;
    expect(v1.pins[0].net_id).toBe("N2");
    expect(v1.pins[1].net_id).toBe("N1");
    expect(v1.params.polarity_explicit).toBe(true);
  });

  test("unsupported_symbol modal offers 1-click Convert to Resistor or Delete", () => {
    const onSave = vi.fn();
    render(
      <EditModal
        target={{ kind: "component", compId: "U1" }}
        ir={makeIr()}
        onSaveIr={onSave}
        onClose={vi.fn()}
      />
    );

    expect(screen.getByText(/Unsupported Symbol/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Convert/i }));
    expect(onSave).toHaveBeenCalledTimes(1);
    const saved = onSave.mock.calls[0][0] as CircuitIR;
    const u1 = saved.components.find((c) => c.id === "U1")!;
    expect(u1.type).toBe("resistor");
    expect(u1.pins.map((p) => p.slot)).toEqual(["p0", "p1"]);
  });

  test("ErcDrawer renders 1-click Set Ground (0) button for MISSING_GROUND and bleed toggle for NO_DC_PATH_TO_GROUND", () => {
    const onQuickFixGround = vi.fn();
    const onQuickFixAc = vi.fn();
    const onToggleBleed = vi.fn();
    const onInspect = vi.fn();
    const ercReport: ErcReport = {
      passed: false,
      suggested_ground_net_id: "N2",
      diagnostics: [
        {
          code: "MISSING_GROUND",
          severity: "error",
          message: "No ground symbol detected.",
          component_ids: [],
          net_ids: ["N2"],
          bbox: null,
        },
        {
          code: "MISSING_AC_STIMULUS",
          severity: "error",
          message: "No AC source magnitude set.",
          component_ids: ["V1"],
          net_ids: [],
          bbox: null,
        },
        {
          code: "NO_DC_PATH_TO_GROUND",
          severity: "warning",
          message: "Floating capacitive node N1 has no DC path to ground.",
          component_ids: [],
          net_ids: ["N1"],
          bbox: null,
        },
      ],
    };

    render(
      <ErcDrawer
        open={true}
        ercReport={ercReport}
        ir={makeIr()}
        analysisMode="ac"
        bleedFloatingAc={false}
        onClose={vi.fn()}
        onQuickFixGround={onQuickFixGround}
        onQuickFixAcStimulus={onQuickFixAc}
        onToggleBleedAc={onToggleBleed}
        onInspectComponent={onInspect}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /Set Ground '0'/i }));
    expect(onQuickFixGround).toHaveBeenCalledWith("N2");

    fireEvent.click(screen.getByRole("button", { name: /Set V1 AC = 1 V/i }));
    expect(onQuickFixAc).toHaveBeenCalledWith("V1");

    const bleedCheckbox = screen.getByLabelText(/Add 1 GΩ DC-bleed resistor for AC convergence/i);
    fireEvent.click(bleedCheckbox);
    expect(onToggleBleed).toHaveBeenCalledWith(true);
  });
});
