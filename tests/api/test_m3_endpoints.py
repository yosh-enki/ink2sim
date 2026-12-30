"""Tests for Milestone 3 REST API extensions (/layout, /export/netlist, /samples, CORS)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ink2sim.api.app import create_app
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
    SketchGeometry,
)
from ink2sim.domain.registry import ComponentType


def _dc_divider_with_sketch_geometry() -> CircuitIR:
    return CircuitIR(
        image_size=(1024, 768),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VDC,
                refdes="V1",
                sketch_geometry=SketchGeometry(
                    bbox=(100.0, 200.0, 180.0, 320.0),
                    port_coords=[(140.0, 200.0), (140.0, 320.0)],
                    confidence=0.95,
                ),
                schematic_layout=SchematicPlacement(gx=1, gy=3, orientation_deg=90),
                pins=[PinBinding(slot="pos", net_id="in"), PinBinding(slot="neg", net_id="0")],
                params=ComponentParams(dc_value_si=10.0),
            ),
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                sketch_geometry=SketchGeometry(
                    bbox=(260.0, 160.0, 380.0, 220.0),
                    port_coords=[(260.0, 190.0), (380.0, 190.0)],
                    confidence=0.92,
                ),
                schematic_layout=SchematicPlacement(gx=4, gy=1, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="out")],
                params=ComponentParams(value_si=1000.0),
            ),
            ComponentNode(
                id="R2",
                type=ComponentType.RESISTOR,
                refdes="R2",
                sketch_geometry=SketchGeometry(
                    bbox=(420.0, 240.0, 480.0, 360.0),
                    port_coords=[(450.0, 240.0), (450.0, 360.0)],
                    confidence=0.91,
                ),
                schematic_layout=SchematicPlacement(gx=6, gy=3, orientation_deg=90),
                pins=[PinBinding(slot="p0", net_id="out"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(value_si=1000.0),
            ),
            ComponentNode(
                id="GND1",
                type=ComponentType.GND,
                refdes="GND1",
                sketch_geometry=SketchGeometry(
                    bbox=(280.0, 400.0, 320.0, 440.0),
                    port_coords=[(300.0, 400.0)],
                    confidence=0.98,
                ),
                schematic_layout=SchematicPlacement(gx=4, gy=5, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="in"),
            NetNode(id="out"),
        ],
    )


def test_layout_endpoint_autoroutes_manhattan_polylines_and_preserves_sketch_geometry() -> None:
    client = TestClient(create_app())
    ir = _dc_divider_with_sketch_geometry()
    orig_geom = {
        c.id: c.sketch_geometry.model_dump(mode="json")
        for c in ir.components
        if c.sketch_geometry
    }

    resp = client.post(
        "/api/v1/layout",
        json={"circuit_ir": ir.model_dump(), "snap_grid": False, "analysis_mode": "op"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["erc_report"]["passed"] is True
    routed_nets = body["circuit_ir"]["nets"]
    assert all(len(net["schematic_polylines"]) >= 1 for net in routed_nets)
    for net in routed_nets:
        for poly in net["schematic_polylines"]:
            for (x1, y1), (x2, y2) in zip(poly, poly[1:]):
                assert x1 == x2 or y1 == y2

    returned_geom = {
        c["id"]: c["sketch_geometry"]
        for c in body["circuit_ir"]["components"]
        if c["sketch_geometry"] is not None
    }
    assert returned_geom == orig_geom


def test_simulate_endpoint_returns_autorouted_circuit_ir() -> None:
    client = TestClient(create_app())
    ir = _dc_divider_with_sketch_geometry()
    resp = client.post(
        "/api/v1/simulate",
        json={"circuit_ir": ir.model_dump(), "analysis_mode": "op"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["converged"] is True
    assert body["circuit_ir"] is not None
    assert all(len(net["schematic_polylines"]) >= 1 for net in body["circuit_ir"]["nets"])


def test_export_netlist_uses_production_compiler_and_blocks_on_erc_error() -> None:
    client = TestClient(create_app())
    ir = _dc_divider_with_sketch_geometry()

    ok_resp = client.post(
        "/api/v1/export/netlist",
        json={"circuit_ir": ir.model_dump(), "analysis_mode": "op"},
    )
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["erc_report"]["passed"] is True
    assert "R1" in ok_body["netlist"]
    assert ".op" in ok_body["netlist"]
    assert ok_body["filename"].endswith(".cir")

    dangling_ir = ir.model_copy(deep=True)
    dangling_ir.components[1].pins[1].net_id = "dangling_net"
    dangling_ir.nets.append(NetNode(id="dangling_net"))
    bad_resp = client.post(
        "/api/v1/export/netlist",
        json={"circuit_ir": dangling_ir.model_dump(), "analysis_mode": "op"},
    )
    assert bad_resp.status_code == 200
    bad_body = bad_resp.json()
    assert bad_body["erc_report"]["passed"] is False
    assert bad_body["netlist"] == ""


def test_samples_list_and_image_serving_blocks_path_traversal() -> None:
    client = TestClient(create_app())
    list_resp = client.get("/api/v1/samples")
    assert list_resp.status_code == 200
    samples = list_resp.json()["samples"]
    assert len(samples) >= 5
    first = samples[0]
    assert {
        "id",
        "title",
        "description",
        "category",
        "recommended_analysis",
        "image_url",
    }.issubset(first.keys())

    img_resp = client.get(first["image_url"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert img_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

    assert client.get("/api/v1/samples/nonexistent/image").status_code == 404
    assert client.get("/api/v1/samples/..%2F..%2Fpyproject.toml/image").status_code == 404


def test_cors_origins_configurable_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INK2SIM_CORS_ORIGINS", "http://example.local:8080, http://other.local:3000")
    client = TestClient(create_app())
    resp = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://example.local:8080",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://example.local:8080"


def test_create_app_degrades_gracefully_when_env_models_dir_missing_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    empty_models = tmp_path / "models"
    empty_models.mkdir()
    monkeypatch.setenv("INK2SIM_MODELS_DIR", str(empty_models))

    # Environment-provided empty dir must degrade cleanly to Weights Offline mode.
    client = TestClient(create_app())
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["models_loaded"] is False
    assert health.json()["status"] == "ok"

    # Explicit models_dir argument must still fail fast on missing manifest.
    with pytest.raises(FileNotFoundError):
        create_app(models_dir=empty_models)


def test_floating_ac_bleed_consistent_across_simulate_layout_and_export_netlist() -> None:
    floating_cap_ir = CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VAC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=1, gy=3, orientation_deg=90),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(ac_mag_si=1.0, dc_value_si=0.0),
            ),
            ComponentNode(
                id="C1",
                type=ComponentType.CAPACITOR,
                refdes="C1",
                schematic_layout=SchematicPlacement(gx=4, gy=1, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="mid")],
                params=ComponentParams(value_si=1e-7),
            ),
            ComponentNode(
                id="C2",
                type=ComponentType.CAPACITOR,
                refdes="C2",
                schematic_layout=SchematicPlacement(gx=6, gy=3, orientation_deg=90),
                pins=[PinBinding(slot="p0", net_id="mid"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(value_si=1e-7),
            ),
            ComponentNode(
                id="GND1",
                type=ComponentType.GND,
                refdes="GND1",
                schematic_layout=SchematicPlacement(gx=4, gy=5, orientation_deg=0),
                pins=[PinBinding(slot="p0", net_id="0")],
            ),
        ],
        nets=[
            NetNode(id="0", is_ground=True),
            NetNode(id="in"),
            NetNode(id="mid"),
        ],
    )

    client = TestClient(create_app())
    payload = {
        "circuit_ir": floating_cap_ir.model_dump(),
        "analysis_mode": "both",
        "bleed_floating_ac": True,
    }

    sim_resp = client.post("/api/v1/simulate", json=payload)
    assert sim_resp.status_code == 200
    sim_body = sim_resp.json()
    assert sim_body["converged"] is True
    assert sim_body["erc_report"]["passed"] is True
    assert all(d["severity"] != "error" for d in sim_body["circuit_ir"]["diagnostics"])

    layout_resp = client.post("/api/v1/layout", json=payload)
    assert layout_resp.status_code == 200
    assert layout_resp.json()["erc_report"]["passed"] is True

    export_resp = client.post("/api/v1/export/netlist", json=payload)
    assert export_resp.status_code == 200
    export_body = export_resp.json()
    assert export_body["erc_report"]["passed"] is True
    assert ".ac" in export_body["netlist"].lower()
    assert "1g" in export_body["netlist"].lower()
