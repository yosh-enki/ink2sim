"""Typer command-line interface exposing parse, simulate, run, eval, and serve."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from pydantic import ValidationError

from ink2sim.domain.analysis import AcSweepConfig, AnalysisMode
from ink2sim.domain.ir import CircuitIR
from ink2sim.pipeline.config import PipelineConfig, PipelineMode
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner

app = typer.Typer(
    name="ink2sim",
    help="Self-hosted hand-drawn electrical circuit to SPICE simulation engine.",
    no_args_is_help=True,
)


def _write_or_echo(payload: str, out: Path | None) -> None:
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        typer.echo(f"Wrote output to {out}")
    else:
        typer.echo(payload)


def _weights_unavailable_exit() -> None:
    typer.echo(
        "Perception models are not installed yet: Milestone 2 ONNX detector/OCR weights "
        "are required for CLI image parsing. Use `ink2sim simulate <ir.json>` directly "
        "or run PipelineOrchestrator with test/oracle adapters.",
        err=True,
    )
    raise typer.Exit(code=1)


@app.command()
def parse(
    image: Annotated[Path, typer.Argument(help="Path to input circuit image.")],
    config: Annotated[
        Path | None, typer.Option("--config", help="Optional YAML pipeline config preset.")
    ] = None,
    xray: Annotated[
        bool, typer.Option("--xray", help="Include base64 PNG X-Ray intermediate artifacts.")
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional output JSON file path.")
    ] = None,
) -> None:
    """Parse a hand-drawn circuit image into a typed CircuitIR JSON payload."""
    del xray, out
    if not image.exists():
        typer.echo(f"Input image not found: {image}", err=True)
        raise typer.Exit(code=2)
    if config is not None:
        try:
            PipelineConfig.from_yaml(config)
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"Invalid config '{config}': {exc}", err=True)
            raise typer.Exit(code=2) from exc
    _weights_unavailable_exit()


@app.command()
def simulate(
    ir_json: Annotated[Path, typer.Argument(help="Path to a CircuitIR JSON file.")],
    analysis: Annotated[
        AnalysisMode, typer.Option("--analysis", help="Analysis mode: op, ac, or both.")
    ] = AnalysisMode.OP,
    f_start: Annotated[float, typer.Option("--f-start", help="AC start frequency (Hz).")] = 1.0,
    f_stop: Annotated[float, typer.Option("--f-stop", help="AC stop frequency (Hz).")] = 1e6,
    pts_per_decade: Annotated[
        int, typer.Option("--pts-per-decade", help="AC sweep points per decade.")
    ] = 50,
    bleed_floating_ac: Annotated[
        bool,
        typer.Option(
            "--bleed-floating-ac",
            help="Inject explicit logged 1G bleed resistors on floating capacitive AC nodes.",
        ),
    ] = False,
    timeout: Annotated[
        float, typer.Option("--timeout", help="ngspice subprocess timeout in seconds.")
    ] = 10.0,
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional output JSON file path.")
    ] = None,
) -> None:
    """Validate a CircuitIR JSON file with Static ERC and run direct ngspice simulation."""
    if not ir_json.exists():
        typer.echo(f"CircuitIR file not found: {ir_json}", err=True)
        raise typer.Exit(code=2)
    if not math.isfinite(timeout) or timeout <= 0.0:
        typer.echo(
            f"Invalid --timeout '{timeout}'; expected a finite number > 0.",
            err=True,
        )
        raise typer.Exit(code=2)
    try:
        circuit_ir = CircuitIR.model_validate_json(ir_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        typer.echo(f"Invalid CircuitIR JSON '{ir_json}': {exc}", err=True)
        raise typer.Exit(code=2) from exc

    ac_config = AcSweepConfig(
        f_start_hz=f_start,
        f_stop_hz=f_stop,
        pts_per_decade=pts_per_decade,
    )
    runner = NgspiceRunner(timeout_s=timeout)
    try:
        result = runner.simulate(
            circuit_ir,
            analysis_mode=analysis,
            ac_config=ac_config,
            bleed_floating_ac=bleed_floating_ac,
        )
        _write_or_echo(result.model_dump_json(indent=2), out)
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Simulation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if not result.converged:
        raise typer.Exit(code=1)


@app.command()
def run(
    image: Annotated[Path, typer.Argument(help="Path to input circuit image.")],
    config: Annotated[
        Path | None, typer.Option("--config", help="Optional YAML pipeline config preset.")
    ] = None,
    analysis: Annotated[
        AnalysisMode, typer.Option("--analysis", help="Analysis mode: op, ac, or both.")
    ] = AnalysisMode.OP,
    f_start: Annotated[float, typer.Option("--f-start", help="AC start frequency (Hz).")] = 1.0,
    f_stop: Annotated[float, typer.Option("--f-stop", help="AC stop frequency (Hz).")] = 1e6,
    pts_per_decade: Annotated[
        int, typer.Option("--pts-per-decade", help="AC sweep points per decade.")
    ] = 50,
    bleed_floating_ac: Annotated[
        bool, typer.Option("--bleed-floating-ac", help="Inject explicit 1G AC bleed resistors.")
    ] = False,
    xray: Annotated[
        bool, typer.Option("--xray", help="Include base64 PNG X-Ray intermediate artifacts.")
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional output JSON file path.")
    ] = None,
) -> None:
    """Parse an image and execute ngspice simulation end-to-end."""
    del analysis, f_start, f_stop, pts_per_decade, bleed_floating_ac, xray, out
    if not image.exists():
        typer.echo(f"Input image not found: {image}", err=True)
        raise typer.Exit(code=2)
    if config is not None:
        try:
            PipelineConfig.from_yaml(config)
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"Invalid config '{config}': {exc}", err=True)
            raise typer.Exit(code=2) from exc
    _weights_unavailable_exit()


@app.command(name="eval")
def evaluate(
    manifest_json: Annotated[
        Path | None, typer.Argument(help="Path to dataset manifest.json.")
    ] = None,
    dataset: Annotated[
        Path | None, typer.Option("--dataset", help="Path to dataset manifest.json.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", help="Optional YAML pipeline config preset.")
    ] = None,
    mode: Annotated[
        str | None, typer.Option("--mode", help="Pipeline mode override: ip_baseline or dl_hybrid.")
    ] = None,
    oracle: Annotated[
        bool,
        typer.Option(
            "--oracle/--no-oracle",
            help="Use ground-truth detections/OCR from the manifest for downstream evaluation.",
        ),
    ] = False,
    report: Annotated[
        Path | None, typer.Option("--report", help="Optional evaluation report JSON path.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional evaluation report JSON path (alias).")
    ] = None,
) -> None:
    """Run the partial-GT 5-level non-nested evaluation harness on a manifest."""
    if manifest_json is not None and dataset is not None and manifest_json != dataset:
        typer.echo("Pass either positional manifest_json or --dataset, not both.", err=True)
        raise typer.Exit(code=2)
    manifest_path = dataset or manifest_json
    if manifest_path is None:
        typer.echo("Missing dataset manifest path (provide manifest_json or --dataset).", err=True)
        raise typer.Exit(code=2)
    if not manifest_path.exists():
        typer.echo(f"Manifest file not found: {manifest_path}", err=True)
        raise typer.Exit(code=2)

    if report is not None and out is not None and report != out:
        typer.echo("Pass either --report or --out, not both.", err=True)
        raise typer.Exit(code=2)
    report_path = report or out

    cfg = PipelineConfig()
    if config is not None:
        try:
            cfg = PipelineConfig.from_yaml(config)
        except (OSError, ValueError, ValidationError) as exc:
            typer.echo(f"Invalid config '{config}': {exc}", err=True)
            raise typer.Exit(code=2) from exc
    if mode is not None:
        valid_modes: tuple[PipelineMode, ...] = ("ip_baseline", "dl_hybrid")
        if mode not in valid_modes:
            typer.echo(
                f"Invalid --mode '{mode}'; expected one of {', '.join(valid_modes)}.",
                err=True,
            )
            raise typer.Exit(code=2)
        cfg = cfg.model_copy(update={"mode": mode})

    if cfg.mode == "dl_hybrid":
        typer.echo(
            "Mode 'dl_hybrid' is unavailable: it requires Milestone 2 DL weights/adapters "
            "(U-Net++ / YOLO26s-Pose / PARSeq). Use --mode ip_baseline for oracle evaluation.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        from training.eval.runner import FiveLevelEvalRunner  # type: ignore[import-not-found]
    except ImportError:
        typer.echo(
            "Evaluation harness (training.eval.runner.FiveLevelEvalRunner) is not importable "
            "from the current Python path.",
            err=True,
        )
        raise typer.Exit(code=1) from None

    eval_runner = FiveLevelEvalRunner(use_oracle_perception=oracle, config=cfg)
    try:
        result = eval_runner.evaluate_manifest(manifest_path)
        _write_or_echo(json.dumps(result, indent=2), report_path)
    except (OSError, ValueError) as exc:
        typer.echo(f"Evaluation input error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind TCP port.")] = 8000,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Start the FastAPI REST API server with Uvicorn."""
    uvicorn.run("ink2sim.api.app:app", host=host, port=port, reload=reload)
