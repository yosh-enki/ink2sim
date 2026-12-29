"""REST API tests for FastAPI endpoints (/health, /simulate, /parse, /parse-and-simulate)."""

from __future__ import annotations

import asyncio
import io
import math
import subprocess
import threading

import httpx
from fastapi.testclient import TestClient
from PIL import Image
from training.synthetic.generator import (
    OracleDetectorAdapter,
    OracleOcrAdapter,
    SyntheticRlcGenerator,
)

from ink2sim.api.app import create_app
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    NetNode,
    PinBinding,
    SchematicPlacement,
)
from ink2sim.domain.registry import ComponentType
from ink2sim.pipeline.config import PipelineConfig
from ink2sim.pipeline.orchestrator import PipelineOrchestrator


def _dc_divider_ir() -> CircuitIR:
    return CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VDC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=1, gy=2),
                pins=[PinBinding(slot="pos", net_id="in"), PinBinding(slot="neg", net_id="0")],
                params=ComponentParams(dc_value_si=10.0),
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
                id="R2",
                type=ComponentType.RESISTOR,
                refdes="R2",
                schematic_layout=SchematicPlacement(gx=5, gy=2),
                pins=[PinBinding(slot="p0", net_id="out"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(value_si=1000.0),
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


def _png_bytes(image_rgb) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image_rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint_reports_real_ngspice_45_2():
    client = TestClient(create_app())
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "45.2" in body["ngspice_version"]
    assert isinstance(body["onnx_providers"], list)
    assert body["models_loaded"] is False


def test_simulate_valid_dc_and_ac_and_erc_failure_and_422():
    client = TestClient(create_app())

    dc_resp = client.post(
        "/api/v1/simulate",
        json={"circuit_ir": _dc_divider_ir().model_dump(mode="json"), "analysis_mode": "op"},
    )
    assert dc_resp.status_code == 200
    dc_body = dc_resp.json()
    assert dc_body["converged"] is True
    assert math.isclose(dc_body["dc_op"]["node_voltages"]["out"], 5.0, rel_tol=1e-4)

    # AC circuit
    ac_ir = CircuitIR(
        image_size=(640, 480),
        components=[
            ComponentNode(
                id="V1",
                type=ComponentType.VAC,
                refdes="V1",
                schematic_layout=SchematicPlacement(gx=1, gy=2),
                pins=[PinBinding(slot="p0", net_id="in"), PinBinding(slot="p1", net_id="0")],
                params=ComponentParams(dc_value_si=0.0, ac_mag_si=1.0),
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
    ac_resp = client.post(
        "/api/v1/simulate",
        json={
            "circuit_ir": ac_ir.model_dump(mode="json"),
            "analysis_mode": "ac",
            "ac_config": {"f_start_hz": 1.0, "f_stop_hz": 1e5, "pts_per_decade": 10},
        },
    )
    assert ac_resp.status_code == 200
    assert ac_resp.json()["converged"] is True
    assert "out" in ac_resp.json()["ac_sweep"]["node_traces"]

    # Dangling pin -> HTTP 200 with converged=False and DANGLING_PIN diagnostic.
    dangling = _dc_divider_ir()
    dangling.components.append(
        ComponentNode(
            id="R3",
            type=ComponentType.RESISTOR,
            refdes="R3",
            schematic_layout=SchematicPlacement(gx=7, gy=2),
            pins=[PinBinding(slot="p0", net_id="out"), PinBinding(slot="p1", net_id="float_x")],
            params=ComponentParams(value_si=1000.0),
        )
    )
    dangling.nets.append(NetNode(id="float_x"))
    dangle_resp = client.post(
        "/api/v1/simulate",
        json={"circuit_ir": dangling.model_dump(mode="json"), "analysis_mode": "op"},
    )
    assert dangle_resp.status_code == 200
    dangle_body = dangle_resp.json()
    assert dangle_body["converged"] is False
    assert any(d["code"] == "DANGLING_PIN" for d in dangle_body["erc_report"]["diagnostics"])

    # Invalid schema -> HTTP 422.
    bad_resp = client.post("/api/v1/simulate", json={"circuit_ir": {"bad": True}})
    assert bad_resp.status_code == 422


def test_parse_and_parse_and_simulate_with_injected_orchestrator():
    sample = SyntheticRlcGenerator(seed=42).generate_sample("dc_divider", degraded=False)
    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )
    client = TestClient(create_app(orchestrator=orch))
    png = _png_bytes(sample.image_rgb)

    parse_resp = client.post(
        "/api/v1/parse",
        files={"file": ("circuit.png", png, "image/png")},
        data={"pipeline_mode": "ip_baseline", "include_xray": "true"},
    )
    assert parse_resp.status_code == 200
    parse_body = parse_resp.json()
    assert "circuit_ir" in parse_body
    assert parse_body["erc_report"]["passed"] is True
    assert len(parse_body["xray_artifacts"]) >= 4
    assert "topology" in parse_body["timings_ms"]

    combo_resp = client.post(
        "/api/v1/parse-and-simulate",
        files={"file": ("circuit.png", png, "image/png")},
        data={"pipeline_mode": "ip_baseline", "analysis_mode": "op", "include_xray": "false"},
    )
    assert combo_resp.status_code == 200
    combo_body = combo_resp.json()
    assert combo_body["parse"]["erc_report"]["passed"] is True
    assert combo_body["simulation"]["converged"] is True


def test_parse_returns_503_when_models_missing_or_dl_hybrid_requested():
    sample = SyntheticRlcGenerator(seed=42).generate_sample("dc_divider", degraded=False)
    png = _png_bytes(sample.image_rgb)

    unconfigured = TestClient(create_app())
    r1 = unconfigured.post(
        "/api/v1/parse",
        files={"file": ("circuit.png", png, "image/png")},
        data={"pipeline_mode": "ip_baseline"},
    )
    assert r1.status_code == 503
    assert "ONNX" in r1.json()["detail"]

    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )
    configured = TestClient(create_app(orchestrator=orch))
    r2 = configured.post(
        "/api/v1/parse",
        files={"file": ("circuit.png", png, "image/png")},
        data={"pipeline_mode": "dl_hybrid"},
    )
    assert r2.status_code == 503
    assert "ONNX" in r2.json()["detail"]


def test_parse_rejects_ip_baseline_against_dl_hybrid_orchestrator():
    sample = SyntheticRlcGenerator(seed=42).generate_sample("dc_divider", degraded=False)
    png = _png_bytes(sample.image_rgb)
    dl_orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
        config=PipelineConfig(mode="dl_hybrid", wire_mode="unet"),
    )
    client = TestClient(create_app(orchestrator=dl_orch))

    mismatch = client.post(
        "/api/v1/parse",
        files={"file": ("circuit.png", png, "image/png")},
        data={"pipeline_mode": "ip_baseline"},
    )
    assert mismatch.status_code == 503
    detail = mismatch.json()["detail"]
    assert "ip_baseline" in detail
    assert "dl_hybrid" in detail


def test_parse_and_parse_and_simulate_offload_to_threadpool():
    sample = SyntheticRlcGenerator(seed=42).generate_sample("dc_divider", degraded=False)
    png = _png_bytes(sample.image_rgb)
    base_orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )

    observed_threads: list[int] = []
    orig_parse = base_orch.parse
    orig_parse_and_sim = base_orch.parse_and_simulate

    def _wrapped_parse(*args, **kwargs):
        observed_threads.append(threading.get_ident())
        return orig_parse(*args, **kwargs)

    def _wrapped_parse_and_sim(*args, **kwargs):
        observed_threads.append(threading.get_ident())
        return orig_parse_and_sim(*args, **kwargs)

    base_orch.parse = _wrapped_parse  # type: ignore[method-assign]
    base_orch.parse_and_simulate = _wrapped_parse_and_sim  # type: ignore[method-assign]

    asgi_app = create_app(orchestrator=base_orch)

    async def _exercise() -> tuple[int, int, int]:
        loop_thread = threading.get_ident()
        transport = httpx.ASGITransport(app=asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_parse = await client.post(
                "/api/v1/parse",
                files={"file": ("circuit.png", png, "image/png")},
                data={"pipeline_mode": "ip_baseline"},
            )
            r_combo = await client.post(
                "/api/v1/parse-and-simulate",
                files={"file": ("circuit.png", png, "image/png")},
                data={"pipeline_mode": "ip_baseline", "analysis_mode": "op"},
            )
        return loop_thread, r_parse.status_code, r_combo.status_code

    loop_tid, parse_status, combo_status = asyncio.run(_exercise())
    assert parse_status == 200
    assert combo_status == 200
    assert len(observed_threads) >= 2
    assert all(tid != loop_tid for tid in observed_threads)


def test_parse_returns_400_when_overriding_custom_adapter():
    class _CustomTopology:
        def build(self, image_size, wire_mask, detections):
            raise NotImplementedError

    sample = SyntheticRlcGenerator(seed=42).generate_sample("dc_divider", degraded=False)
    png = _png_bytes(sample.image_rgb)
    base = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )
    custom = PipelineOrchestrator(
        preprocessor=base.preprocessor,
        detector=base.detector,
        wire_segmenter=base.wire_segmenter,
        topology_builder=_CustomTopology(),
        ocr=base.ocr,
        associator=base.associator,
        refiner=base.refiner,
        erc_validator=base.erc_validator,
        simulator=base.simulator,
        config=base.config,
    )
    client = TestClient(create_app(orchestrator=custom))
    resp = client.post(
        "/api/v1/parse",
        files={"file": ("circuit.png", png, "image/png")},
        data={"pipeline_mode": "ip_baseline", "crossing_mode": "twopass"},
    )
    assert resp.status_code == 400
    assert "_CustomTopology" in resp.json()["detail"]


def test_health_returns_degraded_on_ngspice_timeout():
    class _TimeoutSim:
        def get_version(self) -> str:
            raise subprocess.TimeoutExpired(cmd=["ngspice", "--version"], timeout=1.0)

    client = TestClient(create_app(simulator=_TimeoutSim()))  # type: ignore[arg-type]
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert "unavailable" in body["ngspice_version"]


def test_parse_routes_enforce_upload_size_limit(monkeypatch):
    import importlib

    app_module = importlib.import_module("ink2sim.api.app")

    sample = SyntheticRlcGenerator(seed=42).generate_sample("dc_divider", degraded=False)
    orch = PipelineOrchestrator.from_ip_baseline(
        detector=OracleDetectorAdapter(sample.detections),
        ocr=OracleOcrAdapter(sample.texts),
    )
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 16)
    client = TestClient(create_app(orchestrator=orch))
    oversized = b"x" * 17

    r_parse = client.post(
        "/api/v1/parse",
        files={"file": ("big.png", oversized, "image/png")},
        data={"pipeline_mode": "ip_baseline"},
    )
    assert r_parse.status_code == 413

    r_combo = client.post(
        "/api/v1/parse-and-simulate",
        files={"file": ("big.png", oversized, "image/png")},
        data={"pipeline_mode": "ip_baseline"},
    )
    assert r_combo.status_code == 413
