"""FastAPI REST API factory serving health, simulate, parse, and parse-and-simulate routes."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from ink2sim.api.samples import list_samples, load_sample_image
from ink2sim.api.schemas import (
    ExportNetlistRequest,
    ExportNetlistResponse,
    HealthResponse,
    LayoutRequest,
    LayoutResponse,
    ParseAndSimulateResponse,
    SampleListResponse,
    SimulateRequest,
)
from ink2sim.domain.analysis import (
    AcSweepConfig,
    AnalysisMode,
    ParseResult,
    SimulationResult,
)
from ink2sim.domain.layout import autoroute_manhattan_nets, snap_sketch_to_schematic_grid
from ink2sim.pipeline.config import AssocMode, PipelineMode, WireMode
from ink2sim.pipeline.orchestrator import PipelineOrchestrator, PipelineUnavailableError
from ink2sim.stages.spice.compiler import SpiceNetlistCompiler
from ink2sim.stages.spice.erc import StaticPhysicsErcValidator
from ink2sim.stages.spice.ngspice_runner import (
    NgspiceRunner,
    validate_with_ac_bleed_policy,
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

_LOCAL_CORS_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
]


def _resolve_cors_origins() -> list[str]:
    raw = os.environ.get("INK2SIM_CORS_ORIGINS", "").strip()
    if raw:
        origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
        if origins:
            return origins
    return list(_LOCAL_CORS_ORIGINS)


async def _read_bounded_upload(file: UploadFile) -> bytes:
    max_bytes = MAX_UPLOAD_BYTES
    image_bytes = await file.read(max_bytes + 1)
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds maximum allowed size of {max_bytes} bytes.",
        )
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    return image_bytes


def _get_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return []
    return list(ort.get_available_providers())


def _resolve_orchestrator(
    orchestrator: PipelineOrchestrator | None,
    *,
    pipeline_mode: PipelineMode,
    crossing_mode: Literal["180deg", "twopass", "off"] | None,
    assoc_mode: AssocMode | None,
) -> PipelineOrchestrator:
    if orchestrator is None:
        if pipeline_mode == "dl_hybrid":
            raise HTTPException(
                status_code=503,
                detail=(
                    "The 'dl_hybrid' pipeline requires Milestone 2 ONNX detector/OCR weights, "
                    "which are not installed yet."
                ),
            )
        raise HTTPException(
            status_code=503,
            detail=(
                "Perception pipeline is unavailable because Milestone 2 ONNX detector/OCR "
                "weights are not installed yet. Submit CircuitIR JSON to POST /api/v1/simulate."
            ),
        )
    supports_live_switch = (
        "unet" in orchestrator._alt_wire_segmenters
        and "ip" in orchestrator._alt_wire_segmenters
    )
    if supports_live_switch:
        target_wire_mode: WireMode = "unet" if pipeline_mode == "dl_hybrid" else "ip"
        try:
            return orchestrator.with_overrides(
                wire_mode=target_wire_mode,
                crossing_mode=crossing_mode,
                assoc_mode=assoc_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if pipeline_mode != orchestrator.config.mode:
        suffix = (
            " Milestone 2 ONNX detector/OCR weights are not installed for 'dl_hybrid'."
            if pipeline_mode == "dl_hybrid"
            else ""
        )
        raise HTTPException(
            status_code=503,
            detail=(
                f"Requested pipeline mode '{pipeline_mode}' does not match configured "
                f"server mode '{orchestrator.config.mode}'.{suffix}"
            ),
        )
    try:
        return orchestrator.with_overrides(crossing_mode=crossing_mode, assoc_mode=assoc_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(
    orchestrator: PipelineOrchestrator | None = None,
    simulator: NgspiceRunner | None = None,
    models_dir: Path | None = None,
) -> FastAPI:
    """Create a FastAPI application with injected orchestrator and ngspice simulator."""
    if orchestrator is None:
        if models_dir is not None:
            orchestrator = PipelineOrchestrator.from_models_dir(Path(models_dir))
        else:
            env_models_dir = os.environ.get("INK2SIM_MODELS_DIR", "").strip()
            if env_models_dir:
                env_path = Path(env_models_dir)
                if (env_path / "manifest.yaml").is_file():
                    orchestrator = PipelineOrchestrator.from_models_dir(env_path)
                else:
                    logger.warning(
                        "INK2SIM_MODELS_DIR=%s has no manifest.yaml; starting in Weights Offline "
                        "mode (manual schematic editing & ngspice simulation remain available).",
                        env_path,
                    )
    sim = simulator or NgspiceRunner()
    erc_validator = getattr(sim, "erc_validator", None) or StaticPhysicsErcValidator()
    compiler = SpiceNetlistCompiler()
    api = FastAPI(
        title="ink2sim API",
        version="0.1.0",
        description="Self-hosted hand-drawn circuit to SPICE simulation engine.",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        status: Literal["ok", "degraded"] = "ok"
        try:
            ngspice_version = sim.get_version()
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            status = "degraded"
            ngspice_version = f"unavailable: {exc}"
        onnx_providers = (
            list(orchestrator.active_providers)
            if orchestrator is not None and orchestrator.active_providers
            else _get_onnx_providers()
        )
        return HealthResponse(
            status=status,
            ngspice_version=ngspice_version,
            onnx_providers=onnx_providers,
            models_loaded=orchestrator is not None,
            manifest_version=orchestrator.manifest_version if orchestrator is not None else None,
        )

    @api.post("/api/v1/simulate", response_model=SimulationResult)
    def simulate(req: SimulateRequest) -> SimulationResult:
        canon_ir, _, _, _ = validate_with_ac_bleed_policy(
            erc_validator,
            req.circuit_ir,
            analysis_mode=req.analysis_mode,
            bleed_floating_ac=req.bleed_floating_ac,
        )
        routed_ir = autoroute_manhattan_nets(canon_ir)
        sim_res = sim.simulate(
            req.circuit_ir,
            analysis_mode=req.analysis_mode,
            ac_config=req.ac_config,
            bleed_floating_ac=req.bleed_floating_ac,
        )
        return sim_res.model_copy(update={"circuit_ir": routed_ir})

    @api.post("/api/v1/layout", response_model=LayoutResponse)
    def layout(req: LayoutRequest) -> LayoutResponse:
        base_ir = snap_sketch_to_schematic_grid(req.circuit_ir) if req.snap_grid else req.circuit_ir
        canon_ir, erc_report, _, _ = validate_with_ac_bleed_policy(
            erc_validator,
            base_ir,
            analysis_mode=req.analysis_mode,
            bleed_floating_ac=req.bleed_floating_ac,
        )
        routed_ir = autoroute_manhattan_nets(canon_ir)
        return LayoutResponse(circuit_ir=routed_ir, erc_report=erc_report)

    @api.post("/api/v1/export/netlist", response_model=ExportNetlistResponse)
    def export_netlist(req: ExportNetlistRequest) -> ExportNetlistResponse:
        canon_ir, erc_report, _, _ = validate_with_ac_bleed_policy(
            erc_validator,
            req.circuit_ir,
            analysis_mode=req.analysis_mode,
            bleed_floating_ac=req.bleed_floating_ac,
        )
        if not erc_report.passed:
            return ExportNetlistResponse(
                netlist="",
                erc_report=erc_report,
                filename="circuit.cir",
            )
        compile_mode = (
            AnalysisMode.AC if req.analysis_mode == AnalysisMode.BOTH else req.analysis_mode
        )
        try:
            compiled = compiler.compile(
                canon_ir,
                analysis=compile_mode,
                ac_config=req.ac_config,
                bleed_floating_ac=req.bleed_floating_ac,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return ExportNetlistResponse(
            netlist=compiled.netlist_text,
            erc_report=erc_report,
            filename=f"ink2sim_{req.analysis_mode.value}.cir",
        )

    @api.get("/api/v1/samples", response_model=SampleListResponse)
    def samples() -> SampleListResponse:
        return SampleListResponse(samples=list_samples())

    @api.get("/api/v1/samples/{sample_id}/image")
    def sample_image(sample_id: str) -> Response:
        try:
            png_bytes = load_sample_image(sample_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.") from exc
        return Response(content=png_bytes, media_type="image/png")

    @api.post("/api/v1/parse", response_model=ParseResult)
    async def parse(
        file: UploadFile = File(...),
        pipeline_mode: PipelineMode = Form("ip_baseline"),
        crossing_mode: Literal["180deg", "twopass", "off"] | None = Form(None),
        assoc_mode: AssocMode | None = Form(None),
        include_xray: bool = Form(False),
        analysis_mode: AnalysisMode = Form(AnalysisMode.OP),
        bleed_floating_ac: bool = Form(False),
    ) -> ParseResult:
        active_orch = _resolve_orchestrator(
            orchestrator,
            pipeline_mode=pipeline_mode,
            crossing_mode=crossing_mode,
            assoc_mode=assoc_mode,
        )
        image_bytes = await _read_bounded_upload(file)
        try:
            return await run_in_threadpool(
                active_orch.parse,
                image_bytes,
                include_xray=include_xray,
                analysis_mode=analysis_mode,
                bleed_floating_ac=bleed_floating_ac,
            )
        except PipelineUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/v1/parse-and-simulate", response_model=ParseAndSimulateResponse)
    async def parse_and_simulate(
        file: UploadFile = File(...),
        pipeline_mode: PipelineMode = Form("ip_baseline"),
        crossing_mode: Literal["180deg", "twopass", "off"] | None = Form(None),
        assoc_mode: AssocMode | None = Form(None),
        include_xray: bool = Form(False),
        analysis_mode: AnalysisMode = Form(AnalysisMode.OP),
        f_start_hz: float = Form(1.0),
        f_stop_hz: float = Form(1e6),
        pts_per_decade: int = Form(50),
        bleed_floating_ac: bool = Form(False),
    ) -> ParseAndSimulateResponse:
        active_orch = _resolve_orchestrator(
            orchestrator,
            pipeline_mode=pipeline_mode,
            crossing_mode=crossing_mode,
            assoc_mode=assoc_mode,
        )
        image_bytes = await _read_bounded_upload(file)
        ac_cfg = AcSweepConfig(
            f_start_hz=f_start_hz,
            f_stop_hz=f_stop_hz,
            pts_per_decade=pts_per_decade,
        )
        try:
            parse_res, sim_res = await run_in_threadpool(
                active_orch.parse_and_simulate,
                image_bytes,
                analysis=analysis_mode,
                ac_config=ac_cfg,
                bleed_floating_ac=bleed_floating_ac,
                include_xray=include_xray,
            )
        except PipelineUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ParseAndSimulateResponse(parse=parse_res, simulation=sim_res)

    return api


app = create_app()
