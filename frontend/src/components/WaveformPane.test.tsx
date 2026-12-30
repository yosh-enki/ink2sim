import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { CircuitIR, ProbeTrace, SimulationResult } from "../types/circuit";
import { interpolateLogFreq } from "./BodePlotter";
import { WaveformPane } from "./WaveformPane";

const minimalIr: CircuitIR = {
  schema_version: "1.0",
  image_size: [1024, 768],
  components: [],
  nets: [
    { id: "0", label: "GND", is_ground: true, sketch_wire_pixels_ref: null, schematic_polylines: [] },
    { id: "OUT", label: "VOUT", is_ground: false, sketch_wire_pixels_ref: null, schematic_polylines: [] },
  ],
  unresolved_texts: [],
  diagnostics: [],
};

const dcSimulation: SimulationResult = {
  converged: true,
  erc_report: { passed: true, suggested_ground_net_id: null, diagnostics: [] },
  netlist: "* dc",
  dc_op: {
    node_voltages: { OUT: 5.0 },
    branch_currents: { R1: 0.0005 },
    element_powers: { R1: 0.0025 },
  },
  ac_sweep: null,
  ngspice_log: "ok",
  error_code: null,
  injected_bleed_nodes: [],
  refdes_to_id: { R1: "R1" },
  elapsed_ms: 12,
  circuit_ir: null,
};

const acSimulation: SimulationResult = {
  converged: true,
  erc_report: { passed: true, suggested_ground_net_id: null, diagnostics: [] },
  netlist: "* ac",
  dc_op: dcSimulation.dc_op,
  ac_sweep: {
    freq_hz: [1, 10, 100, 1000, 10000, 100000],
    node_traces: {
      OUT: {
        mag_db: [0, 0, -0.1, -3.0, -20.0, -40.0],
        phase_deg: [0, -1, -6, -45, -84, -89],
        cutoff_hz: [1000],
      },
    },
    branch_traces: {
      R1: {
        mag_db: [-60, -60, -60.1, -63.0, -80.0, -100.0],
        phase_deg: [0, -1, -6, -45, -84, -89],
        cutoff_hz: [],
      },
    },
  },
  ngspice_log: "ok",
  error_code: null,
  injected_bleed_nodes: [],
  refdes_to_id: { R1: "R1" },
  elapsed_ms: 18,
  circuit_ir: null,
};

const blockedSimulation: SimulationResult = {
  converged: false,
  erc_report: {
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
    ],
  },
  netlist: "",
  dc_op: null,
  ac_sweep: null,
  ngspice_log: "",
  error_code: "ERC_FAILED",
  injected_bleed_nodes: [],
  refdes_to_id: {},
  elapsed_ms: 1,
  circuit_ir: null,
};

describe("BodePlotter & WaveformPane", () => {
  test("interpolateLogFreq handles log interpolation, boundary clamping, and empty/non-positive arrays safely", () => {
    expect(interpolateLogFreq([], [], 100)).toBeNull();
    expect(interpolateLogFreq([0, -10], [0, -20], 10)).toBeNull();
    expect(interpolateLogFreq([10], [-3], 100)).toBe(-3);
    // Log midpoint between 10 and 1000 is 100 -> halfway between 0 and -20 = -10
    expect(interpolateLogFreq([10, 1000], [0, -20], 100)).toBeCloseTo(-10, 4);
    expect(interpolateLogFreq([10, 1000], [0, -20], 1)).toBe(0);
    expect(interpolateLogFreq([10, 1000], [0, -20], 5000)).toBe(-20);
  });

  test("renders pure-black DC operating-point table with V(net), I(comp), P(comp) and DC label toggle", () => {
    const onToggleDcLabels = vi.fn();
    render(
      <WaveformPane
        analysisMode="op"
        simulation={dcSimulation}
        ir={minimalIr}
        traces={[]}
        showDcLabels={false}
        onToggleDcLabels={onToggleDcLabels}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onRemoveTrace={vi.fn()}
        onOpenErc={vi.fn()}
      />
    );

    expect(screen.getByText("5.00 V")).toBeInTheDocument();
    expect(screen.getByText("500.0 µA")).toBeInTheDocument();
    expect(screen.getByText("2.50 mW")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Show DC Labels on Schematic/i }));
    expect(onToggleDcLabels).toHaveBeenCalledTimes(1);
  });

  test("renders Bode trace legend pills with auto -3 dB cutoff badges and click-to-remove", () => {
    const onRemoveTrace = vi.fn();
    const traces: ProbeTrace[] = [
      { kind: "voltage", key: "OUT", label: "V(VOUT)", color: "#22c55e" },
    ];
    render(
      <WaveformPane
        analysisMode="ac"
        simulation={acSimulation}
        ir={minimalIr}
        traces={traces}
        showDcLabels={false}
        onToggleDcLabels={vi.fn()}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onRemoveTrace={onRemoveTrace}
        onOpenErc={vi.fn()}
      />
    );

    expect(screen.getByText("V(VOUT)")).toBeInTheDocument();
    expect(screen.getByText(/fc = 1\.00 kHz/i)).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("remove-trace-voltage-OUT"));
    expect(onRemoveTrace).toHaveBeenCalledWith(traces[0]);
  });

  test("shows ERC-blocked state with zero fabricated numbers when simulation.converged is false", () => {
    const onOpenErc = vi.fn();
    render(
      <WaveformPane
        analysisMode="op"
        simulation={blockedSimulation}
        ir={minimalIr}
        traces={[]}
        showDcLabels={false}
        onToggleDcLabels={vi.fn()}
        onToggleNetProbe={vi.fn()}
        onToggleComponentProbe={vi.fn()}
        onRemoveTrace={vi.fn()}
        onOpenErc={onOpenErc}
      />
    );

    expect(screen.getByText(/Simulation Blocked/i)).toBeInTheDocument();
    expect(screen.getByText(/MISSING_GROUND/i)).toBeInTheDocument();
    expect(screen.queryByText("5.00 V")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Open ERC Inspector/i }));
    expect(onOpenErc).toHaveBeenCalledTimes(1);
  });
});
