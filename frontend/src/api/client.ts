import {
  AcSweepConfig,
  AnalysisMode,
  AssocMode,
  CircuitIR,
  CrossingMode,
  ExportNetlistResponse,
  HealthResponse,
  LayoutResponse,
  ParseAndSimulateResponse,
  ParseResult,
  PipelineMode,
  SampleEntry,
  SimulationResult,
} from "../types/circuit";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(`API ${status}: ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const payload = (await resp.json()) as { detail?: unknown };
      if (typeof payload.detail === "string") {
        detail = payload.detail;
      } else if (payload.detail !== undefined) {
        detail = JSON.stringify(payload.detail);
      }
    } catch {
      // Keep statusText if body is not JSON
    }
    throw new ApiError(resp.status, detail);
  }
  return (await resp.json()) as T;
}

export interface ParseOptions {
  pipelineMode: PipelineMode;
  includeXray?: boolean;
  analysisMode?: AnalysisMode;
  crossingMode?: CrossingMode;
  assocMode?: AssocMode;
  bleedFloatingAc?: boolean;
}

export interface ParseAndSimulateOptions extends ParseOptions {
  acConfig?: AcSweepConfig;
}

export const apiClient = {
  async health(): Promise<HealthResponse> {
    const resp = await fetch("/api/v1/health");
    return handleJson<HealthResponse>(resp);
  },

  async listSamples(): Promise<SampleEntry[]> {
    const resp = await fetch("/api/v1/samples");
    const data = await handleJson<{ samples: SampleEntry[] }>(resp);
    return data.samples;
  },

  async fetchSampleBlob(sample: SampleEntry): Promise<Blob> {
    const resp = await fetch(sample.image_url);
    if (!resp.ok) {
      throw new ApiError(resp.status, `Failed to load sample '${sample.id}'.`);
    }
    return resp.blob();
  },

  async parse(file: Blob, filename: string, opts: ParseOptions): Promise<ParseResult> {
    const form = new FormData();
    form.append("file", file, filename);
    form.append("pipeline_mode", opts.pipelineMode);
    form.append("include_xray", String(opts.includeXray ?? true));
    form.append("analysis_mode", opts.analysisMode ?? "op");
    form.append("bleed_floating_ac", String(opts.bleedFloatingAc ?? false));
    if (opts.crossingMode) {
      form.append("crossing_mode", opts.crossingMode);
    }
    if (opts.assocMode) {
      form.append("assoc_mode", opts.assocMode);
    }
    const resp = await fetch("/api/v1/parse", { method: "POST", body: form });
    return handleJson<ParseResult>(resp);
  },

  async parseAndSimulate(
    file: Blob,
    filename: string,
    opts: ParseAndSimulateOptions
  ): Promise<ParseAndSimulateResponse> {
    const form = new FormData();
    form.append("file", file, filename);
    form.append("pipeline_mode", opts.pipelineMode);
    form.append("include_xray", String(opts.includeXray ?? true));
    form.append("analysis_mode", opts.analysisMode ?? "op");
    form.append("bleed_floating_ac", String(opts.bleedFloatingAc ?? false));
    if (opts.crossingMode) {
      form.append("crossing_mode", opts.crossingMode);
    }
    if (opts.assocMode) {
      form.append("assoc_mode", opts.assocMode);
    }
    if (opts.acConfig) {
      form.append("f_start_hz", String(opts.acConfig.f_start_hz));
      form.append("f_stop_hz", String(opts.acConfig.f_stop_hz));
      form.append("pts_per_decade", String(opts.acConfig.pts_per_decade));
    }
    const resp = await fetch("/api/v1/parse-and-simulate", {
      method: "POST",
      body: form,
    });
    return handleJson<ParseAndSimulateResponse>(resp);
  },

  async layout(
    circuitIr: CircuitIR,
    opts: {
      snapGrid?: boolean;
      analysisMode?: AnalysisMode;
      bleedFloatingAc?: boolean;
    } = {}
  ): Promise<LayoutResponse> {
    const resp = await fetch("/api/v1/layout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        circuit_ir: circuitIr,
        snap_grid: opts.snapGrid ?? false,
        analysis_mode: opts.analysisMode ?? "op",
        bleed_floating_ac: opts.bleedFloatingAc ?? false,
      }),
    });
    return handleJson<LayoutResponse>(resp);
  },

  async simulate(
    circuitIr: CircuitIR,
    opts: {
      analysisMode: AnalysisMode;
      acConfig?: AcSweepConfig;
      bleedFloatingAc?: boolean;
    }
  ): Promise<SimulationResult> {
    const resp = await fetch("/api/v1/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        circuit_ir: circuitIr,
        analysis_mode: opts.analysisMode,
        ac_config: opts.acConfig ?? null,
        bleed_floating_ac: opts.bleedFloatingAc ?? false,
      }),
    });
    return handleJson<SimulationResult>(resp);
  },

  async exportNetlist(
    circuitIr: CircuitIR,
    opts: {
      analysisMode: AnalysisMode;
      acConfig?: AcSweepConfig;
      bleedFloatingAc?: boolean;
    }
  ): Promise<ExportNetlistResponse> {
    const resp = await fetch("/api/v1/export/netlist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        circuit_ir: circuitIr,
        analysis_mode: opts.analysisMode,
        ac_config: opts.acConfig ?? null,
        bleed_floating_ac: opts.bleedFloatingAc ?? false,
      }),
    });
    return handleJson<ExportNetlistResponse>(resp);
  },
};
