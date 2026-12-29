"""CLI tests for Typer commands in ink2sim.cli.main."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ink2sim.cli.main import app
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
)
from ink2sim.domain.registry import ComponentType

runner = CliRunner()


def _write_rc_ir(tmp_path: Path) -> Path:
    ir = CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VAC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=1, gy=2),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(dc_value_si=5.0, ac_mag_si=1.0),
            ),
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                schematic_layout=SchematicPlacement(gx=3, gy=1),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="out")],
                params=ComponentParams(value_si=1000.0),
            ),
            ComponentNode(
                id="C1",
                type=ComponentType.CAPACITOR,
                refdes="C1",
                schematic_layout=SchematicPlacement(gx=5, gy=2),
                pins=[PinBinding(slot="p0", net_id="out"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(value_si=1e-6),
            ),
            ComponentNode(
                id="G1",
                type=ComponentType.GND,
                refdes="G1",
                schematic_layout=SchematicPlacement(gx=1, gy=4),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
        ],
        nets=[NetNode(id="0", is_ground=True), NetNode(id="in"), NetNode(id="out")],
    )
    ir_path = tmp_path / "rc.json"
    ir_path.write_text(ir.model_dump_json(indent=2), encoding="utf-8")
    return ir_path


def test_cli_simulate_both_outputs_valid_json(tmp_path: Path):
    ir_path = _write_rc_ir(tmp_path)
    result = runner.invoke(app, ["simulate", str(ir_path), "--analysis", "both"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["converged"] is True
    assert math.isclose(payload["dc_op"]["node_voltages"]["out"], 5.0, rel_tol=1e-4)
    assert "out" in payload["ac_sweep"]["node_traces"]


def test_cli_simulate_out_file_and_erc_failure_exit_nonzero(tmp_path: Path):
    ir_path = _write_rc_ir(tmp_path)
    out_path = tmp_path / "sim.json"
    ok_res = runner.invoke(
        app, ["simulate", str(ir_path), "--analysis", "op", "--out", str(out_path)]
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert out_path.exists()
    assert json.loads(out_path.read_text(encoding="utf-8"))["converged"] is True

    bad_ir = CircuitIR(image_size=(320, 240), components=[], nets=[])
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(bad_ir.model_dump_json(), encoding="utf-8")
    bad_res = runner.invoke(app, ["simulate", str(bad_path), "--analysis", "op"])
    assert bad_res.exit_code != 0


def test_cli_exposes_all_milestone_commands():
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in ("parse", "simulate", "run", "eval", "serve"):
        assert cmd in help_res.stdout


@pytest.mark.parametrize("bad_timeout", ["0", "-1", "nan", "inf"])
def test_cli_simulate_rejects_invalid_timeout(tmp_path: Path, bad_timeout: str):
    ir_path = _write_rc_ir(tmp_path)
    res = runner.invoke(app, ["simulate", str(ir_path), "--timeout", bad_timeout])
    assert res.exit_code == 2
    assert "timeout" in res.output.lower()
    assert "Traceback" not in res.output


def test_cli_simulate_handles_runtime_error_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from ink2sim.stages.spice.ngspice_runner import NgspiceRunner

    def _boom(self, *args, **kwargs):
        raise RuntimeError("ngspice boom")

    monkeypatch.setattr(NgspiceRunner, "simulate", _boom)
    ir_path = _write_rc_ir(tmp_path)
    res = runner.invoke(app, ["simulate", str(ir_path)])
    assert res.exit_code == 1
    assert "ngspice boom" in res.output
    assert "Traceback" not in res.output


def test_cli_eval_handles_corrupt_manifest_and_missing_wire_mask_cleanly(tmp_path: Path):
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    res_corrupt = runner.invoke(app, ["eval", "--dataset", str(corrupt), "--oracle"])
    assert res_corrupt.exit_code == 2
    assert "Traceback" not in res_corrupt.output

    from PIL import Image

    img_path = tmp_path / "img.png"
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(img_path, format="PNG")
    bad_manifest = tmp_path / "manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "image_path": str(img_path),
                        "wire_mask_path": str(tmp_path / "missing_mask.png"),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_missing_mask = runner.invoke(app, ["eval", "--dataset", str(bad_manifest), "--oracle"])
    assert res_missing_mask.exit_code == 2
    assert "missing_mask.png" in res_missing_mask.output
    assert "Traceback" not in res_missing_mask.output
