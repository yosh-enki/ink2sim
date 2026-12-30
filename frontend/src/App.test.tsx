import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, test, vi } from "vitest";
import App from "./App";
import { apiClient } from "./api/client";
import {
  CircuitIR,
  HealthResponse,
  ParseAndSimulateResponse,
  SampleEntry,
  XRayArtifact,
} from "./types/circuit";

const TINY_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

function makeMockIr(): CircuitIR {
  return {
    schema_version: "1.0",
    image_size: [1024, 768],
    components: [
      {
        id: "V1",
        type: "vac",
        refdes: "V1",
        sketch_geometry: {
          bbox: [100, 180, 180, 320],
          port_coords: [
            [140, 180],
            [140, 320],
          ],
          confidence: 0.96,
        },
        schematic_layout: { gx: 2, gy: 4, orientation_deg: 90 },
        pins: [
          { slot: "p0", net_id: "IN", confidence: 1 },
          { slot: "p1", net_id: "0", confidence: 1 },
        ],
        params: {
          value_si: null,
          display_value: "1V",
          dc_value_si: 0,
          ac_mag_si: 1,
          ac_phase_deg: 0,
          freq_hz: null,
          polarity_explicit: false,
          raw_ocr: "1V",
          ocr_confidence: 0.94,
        },
        provenance: "detected",
      },
      {
        id: "R1",
        type: "resistor",
        refdes: "R1",
        sketch_geometry: {
          bbox: [260, 150, 380, 210],
          port_coords: [
            [260, 180],
            [380, 180],
          ],
          confidence: 0.95,
        },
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
          ocr_confidence: 0.97,
        },
        provenance: "detected",
      },
    ],
    nets: [
      {
        id: "0",
        label: "GND",
        is_ground: true,
        sketch_wire_pixels_ref: null,
        schematic_polylines: [],
      },
      {
        id: "IN",
        label: null,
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
    ],
    unresolved_texts: [],
    diagnostics: [],
  };
}

function makeMockXray(): XRayArtifact[] {
  return [
    {
      name: "normalized_rgb",
      stage: "preprocess",
      image_b64: TINY_PNG_B64,
      width: 1024,
      height: 768,
      metadata: {},
    },
    {
      name: "normalized_gray",
      stage: "preprocess",
      image_b64: TINY_PNG_B64,
      width: 1024,
      height: 768,
      metadata: {},
    },
    {
      name: "unet_binary",
      stage: "wire",
      image_b64: TINY_PNG_B64,
      width: 1024,
      height: 768,
      metadata: { wire_mode: "unet", fg_ratio: 0.042 },
    },
    {
      name: "ip_comparison_binary",
      stage: "wire",
      image_b64: TINY_PNG_B64,
      width: 1024,
      height: 768,
      metadata: { wire_mode: "ip", fg_ratio: 0.055 },
    },
    {
      name: "detections_ports",
      stage: "detect",
      image_b64: TINY_PNG_B64,
      width: 1024,
      height: 768,
      metadata: {
        detections: [
          {
            type: "resistor",
            bbox: [260, 150, 380, 210],
            ports: [
              [260, 180, 2],
              [380, 180, 2],
            ],
            confidence: 0.95,
          },
        ],
      },
    },
    {
      name: "topology_graph",
      stage: "topology",
      image_b64: TINY_PNG_B64,
      width: 1024,
      height: 768,
      metadata: {
        net_count: 3,
        component_count: 2,
        crossing_mode: "180deg",
        crossover_count: 0,
        junction_count: 0,
      },
    },
    {
      name: "ocr_association",
      stage: "associate",
      image_b64: TINY_PNG_B64,
      width: 1024,
      height: 768,
      metadata: {
        ocr_detections: [
          {
            raw_text: "1k",
            bbox: [290, 110, 350, 140],
            confidence: 0.97,
            matched_component_id: "R1",
            matched_refdes: "R1",
          },
        ],
      },
    },
  ];
}

const mockSamples: SampleEntry[] = [
  {
    id: "ac_rc_lowpass",
    title: "AC RC Low-Pass Filter",
    description: "First-order RC filter",
    category: "ac",
    recommended_analysis: "ac",
    image_url: "/api/v1/samples/ac_rc_lowpass/image",
  },
];

const mockHealthOnline: HealthResponse = {
  status: "ok",
  ngspice_version: "ngspice 45.2",
  onnx_providers: ["CUDAExecutionProvider", "CPUExecutionProvider"],
  models_loaded: true,
  manifest_version: "m2-l4-v2",
};

const mockParseAndSim: ParseAndSimulateResponse = {
  parse: {
    circuit_ir: makeMockIr(),
    erc_report: { passed: true, suggested_ground_net_id: null, diagnostics: [] },
    xray_artifacts: makeMockXray(),
    timings_ms: { preprocess: 8, detect: 42, wire: 95, topology: 12, ocr: 18, associate: 2 },
  },
  simulation: {
    converged: true,
    erc_report: { passed: true, suggested_ground_net_id: null, diagnostics: [] },
    netlist: "* ink2sim\nR1 IN OUT 1000\n.op\n.end",
    dc_op: {
      node_voltages: { IN: 0, OUT: 0 },
      branch_currents: { R1: 0 },
      element_powers: { R1: 0 },
    },
    ac_sweep: {
      freq_hz: [1, 100, 1000, 100000],
      node_traces: {
        OUT: { mag_db: [0, -0.1, -3, -40], phase_deg: [0, -5, -45, -89], cutoff_hz: [1000] },
      },
      branch_traces: {},
    },
    ngspice_log: "ngspice 45.2 ok",
    error_code: null,
    injected_bleed_nodes: [],
    refdes_to_id: { R1: "R1", V1: "V1" },
    elapsed_ms: 14,
    circuit_ir: makeMockIr(),
  },
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("App workbench integration", () => {
  test("loads health and samples on mount, switches left tabs, and displays IP vs DL 5-stage X-Ray", async () => {
    vi.spyOn(apiClient, "health").mockResolvedValue(mockHealthOnline);
    vi.spyOn(apiClient, "listSamples").mockResolvedValue(mockSamples);
    vi.spyOn(apiClient, "fetchSampleBlob").mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    vi.spyOn(apiClient, "parseAndSimulate").mockResolvedValue(mockParseAndSim);

    render(<App />);
    expect(await screen.findByText(/CUDA/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Samples/i }));
    fireEvent.click(await screen.findByText("AC RC Low-Pass Filter"));
    await waitFor(() => expect(apiClient.parseAndSimulate).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole("tab", { name: "ip_vs_dl_xray" }));
    expect(screen.getByText(/Stage 1 — Classical IP Prep/i)).toBeInTheDocument();
    expect(screen.getByText(/Stage 2 — Wire Extraction/i)).toBeInTheDocument();
    expect(screen.getByText(/Stage 3 — YOLO26s-Pose/i)).toBeInTheDocument();
    expect(screen.getByText(/Stage 4 — Wire CC-Guided Graph/i)).toBeInTheDocument();
    expect(screen.getByText(/Stage 5 — PARSeq OCR/i)).toBeInTheDocument();
  });

  test("renders SketchOverlay aligned to CircuitIR.image_size with toggleable YOLO/port/wire/OCR checkboxes", async () => {
    vi.spyOn(apiClient, "health").mockResolvedValue(mockHealthOnline);
    vi.spyOn(apiClient, "listSamples").mockResolvedValue(mockSamples);
    vi.spyOn(apiClient, "fetchSampleBlob").mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    vi.spyOn(apiClient, "parseAndSimulate").mockResolvedValue(mockParseAndSim);

    render(<App />);
    await screen.findByText(/CUDA/i);
    fireEvent.click(screen.getByRole("button", { name: /Samples/i }));
    fireEvent.click(await screen.findByText("AC RC Low-Pass Filter"));
    await waitFor(() => expect(apiClient.parseAndSimulate).toHaveBeenCalled());

    fireEvent.click(screen.getByRole("tab", { name: "sketch_overlay.png" }));
    const overlaySvg = screen.getByTestId("sketch-overlay-svg");
    expect(overlaySvg).toHaveAttribute("viewBox", "0 0 1024 768");
    expect(screen.getByLabelText(/YOLO26 Boxes/i)).toBeChecked();
    expect(screen.getByLabelText(/Ordered Port Dots/i)).toBeChecked();
    expect(screen.getByLabelText(/Wire Mask/i)).toBeChecked();
    expect(screen.getByLabelText(/OCR Boxes/i)).toBeChecked();

    fireEvent.click(screen.getByLabelText(/YOLO26 Boxes/i));
    expect(screen.getByLabelText(/YOLO26 Boxes/i)).not.toBeChecked();
  });

  test("handles models_loaded=false gracefully without crashing while keeping manual schematic tools active", async () => {
    vi.spyOn(apiClient, "health").mockResolvedValue({
      ...mockHealthOnline,
      models_loaded: false,
      manifest_version: null,
      onnx_providers: ["CPUExecutionProvider"],
    });
    vi.spyOn(apiClient, "listSamples").mockResolvedValue([]);

    render(<App />);
    expect(await screen.findByText(/Weights Offline/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Wire/i })).toBeEnabled();
    expect(screen.getByRole("button", { name: /Probe/i })).toBeEnabled();
  });

  test("switching pipeline mode between dl_hybrid and ip_baseline re-parses the active image", async () => {
    vi.spyOn(apiClient, "health").mockResolvedValue(mockHealthOnline);
    vi.spyOn(apiClient, "listSamples").mockResolvedValue(mockSamples);
    vi.spyOn(apiClient, "fetchSampleBlob").mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    const parseSpy = vi
      .spyOn(apiClient, "parseAndSimulate")
      .mockResolvedValue(mockParseAndSim);

    render(<App />);
    await screen.findByText(/CUDA/i);
    fireEvent.click(screen.getByRole("button", { name: /Samples/i }));
    fireEvent.click(await screen.findByText("AC RC Low-Pass Filter"));
    await waitFor(() => expect(parseSpy).toHaveBeenCalledTimes(1));

    const modeSelect = screen.getByLabelText(/Pipeline mode/i);
    fireEvent.change(modeSelect, { target: { value: "ip_baseline" } });
    await waitFor(() => expect(parseSpy).toHaveBeenCalledTimes(2));
    expect(parseSpy.mock.calls[1][2].pipelineMode).toBe("ip_baseline");
  });

  test("SketchOverlay preserves original port slot indices when slot 0 is occluded and uses SVG luminance mask for wire overlay", async () => {
    const occludedXray = makeMockXray().map((art) =>
      art.name === "detections_ports"
        ? {
            ...art,
            metadata: {
              detections: [
                {
                  type: "vdc",
                  bbox: [100, 180, 180, 320],
                  ports: [
                    [140, 180, 0],
                    [140, 320, 2],
                  ],
                  confidence: 0.96,
                },
              ],
            },
          }
        : art
    );
    vi.spyOn(apiClient, "health").mockResolvedValue(mockHealthOnline);
    vi.spyOn(apiClient, "listSamples").mockResolvedValue(mockSamples);
    vi.spyOn(apiClient, "fetchSampleBlob").mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    vi.spyOn(apiClient, "parseAndSimulate").mockResolvedValue({
      ...mockParseAndSim,
      parse: { ...mockParseAndSim.parse, xray_artifacts: occludedXray },
    });

    render(<App />);
    await screen.findByText(/CUDA/i);
    fireEvent.click(screen.getByRole("button", { name: /Samples/i }));
    fireEvent.click(await screen.findByText("AC RC Low-Pass Filter"));
    await waitFor(() => expect(apiClient.parseAndSimulate).toHaveBeenCalled());

    fireEvent.click(screen.getByRole("tab", { name: "sketch_overlay.png" }));
    expect(screen.getByText("p1")).toBeInTheDocument();
    expect(screen.queryByText("p0")).not.toBeInTheDocument();
    expect(screen.getByTestId("wire-mask-overlay-rect")).toBeInTheDocument();
  });

  test("ignores stale out-of-order simulate responses and clears activeImage on CircuitIR JSON import", async () => {
    vi.spyOn(apiClient, "health").mockResolvedValue(mockHealthOnline);
    vi.spyOn(apiClient, "listSamples").mockResolvedValue(mockSamples);
    vi.spyOn(apiClient, "fetchSampleBlob").mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    const parseSpy = vi.spyOn(apiClient, "parseAndSimulate").mockResolvedValue(mockParseAndSim);

    let resolveFirst!: (val: typeof mockParseAndSim.simulation) => void;
    let resolveSecond!: (val: typeof mockParseAndSim.simulation) => void;
    let callNum = 0;
    vi.spyOn(apiClient, "simulate").mockImplementation(
      () =>
        new Promise((resolve) => {
          callNum += 1;
          if (callNum === 1) resolveFirst = resolve;
          else resolveSecond = resolve;
        })
    );

    const { container } = render(<App />);
    await screen.findByText(/CUDA/i);
    fireEvent.click(screen.getByRole("button", { name: /Samples/i }));
    fireEvent.click(await screen.findByText("AC RC Low-Pass Filter"));
    await waitFor(() => expect(parseSpy).toHaveBeenCalledTimes(1));

    // Trigger two rapid Run calls; resolve 2nd BEFORE 1st
    fireEvent.click(screen.getByRole("button", { name: /▶ Run/i }));
    // Trigger 2nd via .op DC toggle (not disabled by busy)
    fireEvent.click(screen.getByRole("button", { name: ".op DC" }));
    await waitFor(() => expect(callNum).toBe(2));

    await act(async () => {
      resolveSecond({
        ...mockParseAndSim.simulation,
        netlist: "* SECOND_WINS",
        dc_op: { node_voltages: { OUT: 7.77 }, branch_currents: {}, element_powers: {} },
      });
    });
    expect(await screen.findByText("7.77 V")).toBeInTheDocument();

    await act(async () => {
      resolveFirst({
        ...mockParseAndSim.simulation,
        netlist: "* STALE_FIRST",
        dc_op: { node_voltages: { OUT: 1.11 }, branch_currents: {}, element_powers: {} },
      });
    });
    expect(screen.getByText("7.77 V")).toBeInTheDocument();
    expect(screen.queryByText("1.11 V")).not.toBeInTheDocument();

    // Import CircuitIR JSON -> must clear activeImage so switching pipeline mode does not re-parse old PNG
    const jsonSimSpy = vi.spyOn(apiClient, "simulate").mockResolvedValue({
      ...mockParseAndSim.simulation,
      dc_op: { node_voltages: { OUT: 9.99 }, branch_currents: {}, element_powers: {} },
    });
    const jsonFile = new File([JSON.stringify(makeMockIr())], "custom.json", {
      type: "application/json",
    });
    Object.defineProperty(jsonFile, "text", {
      value: async () => JSON.stringify(makeMockIr()),
    });
    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(fileInput, { target: { files: [jsonFile] } });
    await waitFor(() => expect(jsonSimSpy).toHaveBeenCalledTimes(1));
    expect(await screen.findByText("9.99 V")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Pipeline mode/i), { target: { value: "ip_baseline" } });
    expect(parseSpy).toHaveBeenCalledTimes(1);
  });

  test("displays dynamic ngspice version from health endpoint instead of hardcoded 45.2", async () => {
    vi.spyOn(apiClient, "health").mockResolvedValue({
      ...mockHealthOnline,
      ngspice_version: "ngspice-44.2 : Circuit level simulation program",
    });
    vi.spyOn(apiClient, "listSamples").mockResolvedValue(mockSamples);
    vi.spyOn(apiClient, "fetchSampleBlob").mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    vi.spyOn(apiClient, "parseAndSimulate").mockResolvedValue(mockParseAndSim);

    render(<App />);
    await screen.findByText(/CUDA/i);
    fireEvent.click(screen.getByRole("button", { name: /Samples/i }));
    fireEvent.click(await screen.findByText("AC RC Low-Pass Filter"));
    await waitFor(() => expect(apiClient.parseAndSimulate).toHaveBeenCalled());

    fireEvent.click(screen.getByRole("tab", { name: "netlist.cir" }));
    expect(screen.getAllByText(/ngspice-44\.2/i).length).toBeGreaterThanOrEqual(2);
  });
});
