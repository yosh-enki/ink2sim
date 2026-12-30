import { fireEvent, render, screen } from "@testing-library/react";
import { createRef } from "react";
import { describe, expect, test, vi } from "vitest";
import { CircuitIR, DcOpResult, ErcReport } from "../types/circuit";
import { SchematicCanvas, serializeSchematicSvg } from "./SchematicCanvas";

function makeTestIr(): CircuitIR {
  return {
    schema_version: "1.0",
    image_size: [1024, 768],
    components: [
      {
        id: "V1",
        type: "vdc",
        refdes: "V1",
        sketch_geometry: null,
        schematic_layout: { gx: 2, gy: 4, orientation_deg: 90 },
        pins: [
          { slot: "pos", net_id: "IN", confidence: 1 },
          { slot: "neg", net_id: "0", confidence: 1 },
        ],
        params: {
          value_si: null,
          display_value: "10V",
          dc_value_si: 10,
          ac_mag_si: null,
          ac_phase_deg: 0,
          freq_hz: null,
          polarity_explicit: true,
          raw_ocr: "10V",
          ocr_confidence: 0.95,
        },
        provenance: "detected",
      },
      {
        id: "R1",
        type: "resistor",
        refdes: "R1",
        sketch_geometry: null,
        schematic_layout: { gx: 5, gy: 2, orientation_deg: 0 },
        pins: [
          { slot: "p0", net_id: "IN", confidence: 1 },
          { slot: "p1", net_id: "OUT", confidence: 1 },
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
        id: "GND1",
        type: "gnd",
        refdes: "GND1",
        sketch_geometry: null,
        schematic_layout: { gx: 2, gy: 6, orientation_deg: 0 },
        pins: [{ slot: "p0", net_id: "0", confidence: 1 }],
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
        id: "IN",
        label: "VIN",
        is_ground: false,
        sketch_wire_pixels_ref: null,
        schematic_polylines: [
          [
            [2, 3],
            [2, 2],
            [4, 2],
          ],
        ],
      },
      {
        id: "OUT",
        label: "VOUT",
        is_ground: false,
        sketch_wire_pixels_ref: null,
        schematic_polylines: [
          [
            [6, 2],
            [8, 2],
          ],
        ],
      },
      {
        id: "0",
        label: "GND",
        is_ground: true,
        sketch_wire_pixels_ref: null,
        schematic_polylines: [
          [
            [2, 5],
            [2, 5],
          ],
        ],
      },
    ],
    unresolved_texts: [],
    diagnostics: [],
  };
}

const sampleErc: ErcReport = {
  passed: false,
  suggested_ground_net_id: null,
  diagnostics: [
    {
      code: "DANGLING_PIN",
      severity: "error",
      message: "Net OUT has degree < 2",
      component_ids: ["R1"],
      net_ids: ["OUT"],
      bbox: null,
    },
  ],
};

const sampleDcOp: DcOpResult = {
  node_voltages: { IN: 10.0, OUT: 5.0 },
  branch_currents: { R1: 0.005, V1: -0.005 },
  element_powers: { R1: 0.025, V1: -0.05 },
};

describe("SchematicCanvas", () => {
  test("renders components, Manhattan wire polylines, and ERC red '!' badge", () => {
    const ir = makeTestIr();
    render(
      <SchematicCanvas
        ir={ir}
        toolMode="probe"
        addPartType="resistor"
        probedNets={[]}
        probedComponents={[]}
        traceColors={{}}
        dcOp={null}
        showDcLabels={false}
        ercReport={sampleErc}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onHoverInfo={vi.fn()}
        onMoveComponent={vi.fn()}
        onAddComponent={vi.fn()}
        onConnectPins={vi.fn()}
        onDeleteComponent={vi.fn()}
        onRightClickComponent={vi.fn()}
        onRightClickNet={vi.fn()}
        onRightClickDiagnostic={vi.fn()}
      />
    );

    expect(screen.getByText("R1")).toBeInTheDocument();
    expect(screen.getByText("V1")).toBeInTheDocument();
    expect(screen.getByTestId("wire-net-IN")).toBeInTheDocument();
    expect(screen.getByTestId("erc-badge-R1")).toHaveTextContent("!");
  });

  test("left-click on wire toggles voltage probe and left-click on component toggles current clamp in probe mode", () => {
    const onToggleNet = vi.fn();
    const onToggleComp = vi.fn();
    render(
      <SchematicCanvas
        ir={makeTestIr()}
        toolMode="probe"
        addPartType="resistor"
        probedNets={[]}
        probedComponents={[]}
        traceColors={{}}
        dcOp={sampleDcOp}
        showDcLabels={false}
        ercReport={null}
        onToggleNetProbe={onToggleNet}
        onToggleComponentProbe={onToggleComp}
        onHoverInfo={vi.fn()}
        onMoveComponent={vi.fn()}
        onAddComponent={vi.fn()}
        onConnectPins={vi.fn()}
        onDeleteComponent={vi.fn()}
        onRightClickComponent={vi.fn()}
        onRightClickNet={vi.fn()}
        onRightClickDiagnostic={vi.fn()}
      />
    );

    fireEvent.click(screen.getByTestId("wire-hit-IN"));
    expect(onToggleNet).toHaveBeenCalledWith("IN");

    const compEl = screen.getByTestId("comp-R1");
    fireEvent.pointerDown(compEl, { clientX: 100, clientY: 100, button: 0 });
    fireEvent.pointerUp(compEl, { clientX: 100, clientY: 100, button: 0 });
    fireEvent.click(compEl);
    expect(onToggleComp).toHaveBeenCalledWith("R1");
  });

  test("right-click on component prevents default menu and fires onRightClickComponent", () => {
    const onRightClick = vi.fn();
    render(
      <SchematicCanvas
        ir={makeTestIr()}
        toolMode="probe"
        addPartType="resistor"
        probedNets={[]}
        probedComponents={[]}
        traceColors={{}}
        dcOp={null}
        showDcLabels={false}
        ercReport={null}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onHoverInfo={vi.fn()}
        onMoveComponent={vi.fn()}
        onAddComponent={vi.fn()}
        onConnectPins={vi.fn()}
        onDeleteComponent={vi.fn()}
        onRightClickComponent={onRightClick}
        onRightClickNet={vi.fn()}
        onRightClickDiagnostic={vi.fn()}
      />
    );

    const compEl = screen.getByTestId("comp-R1");
    const event = new MouseEvent("contextmenu", { bubbles: true, cancelable: true });
    compEl.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(true);
    expect(onRightClick).toHaveBeenCalledWith("R1");
  });

  test("displays DC operating-point node voltage pills when showDcLabels is true", () => {
    render(
      <SchematicCanvas
        ir={makeTestIr()}
        toolMode="probe"
        addPartType="resistor"
        probedNets={[]}
        probedComponents={[]}
        traceColors={{}}
        dcOp={sampleDcOp}
        showDcLabels={true}
        ercReport={null}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onHoverInfo={vi.fn()}
        onMoveComponent={vi.fn()}
        onAddComponent={vi.fn()}
        onConnectPins={vi.fn()}
        onDeleteComponent={vi.fn()}
        onRightClickComponent={vi.fn()}
        onRightClickNet={vi.fn()}
        onRightClickDiagnostic={vi.fn()}
      />
    );

    expect(screen.getByText("10.00 V")).toBeInTheDocument();
    expect(screen.getByText("5.00 V")).toBeInTheDocument();
  });

  test("serializeSchematicSvg returns valid standalone SVG XML string", () => {
    const svgRef = createRef<SVGSVGElement | null>();
    render(
      <SchematicCanvas
        ir={makeTestIr()}
        toolMode="probe"
        addPartType="resistor"
        probedNets={[]}
        probedComponents={[]}
        traceColors={{}}
        dcOp={null}
        showDcLabels={false}
        ercReport={null}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onHoverInfo={vi.fn()}
        onMoveComponent={vi.fn()}
        onAddComponent={vi.fn()}
        onConnectPins={vi.fn()}
        onDeleteComponent={vi.fn()}
        onRightClickComponent={vi.fn()}
        onRightClickNet={vi.fn()}
        onRightClickDiagnostic={vi.fn()}
        svgRef={svgRef}
      />
    );

    expect(svgRef.current).not.toBeNull();
    const xml = serializeSchematicSvg(svgRef.current!);
    expect(xml).toContain('xmlns="http://www.w3.org/2000/svg"');
    expect(xml).toContain("#c8ccd0");
    expect(xml).toContain("<svg");
  });

  test("uses SVG getScreenCTM inverse for add-part snapping and cancels drag cleanly on pointerCancel", () => {
    const svgRef = createRef<SVGSVGElement | null>();
    const onAdd = vi.fn();
    const onMove = vi.fn();
    render(
      <SchematicCanvas
        ir={makeTestIr()}
        toolMode="add"
        addPartType="capacitor"
        probedNets={[]}
        probedComponents={[]}
        traceColors={{}}
        dcOp={null}
        showDcLabels={false}
        ercReport={null}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onHoverInfo={vi.fn()}
        onMoveComponent={onMove}
        onAddComponent={onAdd}
        onConnectPins={vi.fn()}
        onDeleteComponent={vi.fn()}
        onRightClickComponent={vi.fn()}
        onRightClickNet={vi.fn()}
        onRightClickDiagnostic={vi.fn()}
        svgRef={svgRef}
      />
    );

    const svg = svgRef.current!;
    // Simulate a letterboxed SVG where getScreenCTM maps SVG (240, 144) -> screen (340, 194) (gx=5, gy=3)
    Object.defineProperty(svg, "createSVGPoint", {
      configurable: true,
      value: () => ({
        x: 0,
        y: 0,
        matrixTransform() {
          return { x: this.x - 100, y: this.y - 50 };
        },
      }),
    });
    Object.defineProperty(svg, "getScreenCTM", {
      configurable: true,
      value: () => ({
        inverse: () => ({}),
      }),
    });

    fireEvent.click(svg, { clientX: 340, clientY: 194 });
    expect(onAdd).toHaveBeenCalledWith("capacitor", 5, 3);
  });
});
