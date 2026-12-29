"""CLI tests for Typer commands in ink2sim.cli.main."""

from __future__ import annotations

import json
import math
from pathlib import Path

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
