import math

import numpy as np
import pytest
from pydantic import ValidationError

from ink2sim.domain.analysis import (
    AcSweepConfig,
    AcSweepResult,
    AcTrace,
    AnalysisMode,
    DcOpResult,
    ParseResult,
    SimulationResult,
    XRayArtifact,
)
from ink2sim.domain.ir import (
    CircuitIR,
    ComponentNode,
    ComponentParams,
    ErcDiagnostic,
    ErcReport,
    NetNode,
    PinBinding,
    SchematicPlacement,
    SketchGeometry,
    TextDetection,
)
from ink2sim.domain.registry import (
    CLASS_ID_TO_TYPE,
    REGISTRY,
    V2_REGISTRY,
    ComponentType,
    V2ReservedType,
)
from ink2sim.ports.stages import (
    NormalizedImage,
    OcrResult,
    RawDetection,
    RefinerPort,
    WireMaskResult,
)
from ink2sim.stages.refine.noop_refiner import NoOpRefiner


def test_registry_has_exact_12_v1_classes_and_polarity_rules():
    assert len(REGISTRY) == 12
    assert set(CLASS_ID_TO_TYPE.keys()) == set(range(12))
    assert REGISTRY[ComponentType.RESISTOR].pin_slots == ("p0", "p1")
    assert REGISTRY[ComponentType.RESISTOR].polarized is False
    assert REGISTRY[ComponentType.VDC].pin_slots == ("pos", "neg")
    assert REGISTRY[ComponentType.VDC].polarized is True
    assert REGISTRY[ComponentType.VAC].pin_slots == ("p0", "p1")
    assert REGISTRY[ComponentType.VAC].polarized is False
    assert REGISTRY[ComponentType.IDC].pin_slots == ("tail", "head")
    assert REGISTRY[ComponentType.IDC].polarized is True
    assert REGISTRY[ComponentType.IAC].pin_slots == ("tail", "head")
    assert REGISTRY[ComponentType.IAC].polarized is True
    assert REGISTRY[ComponentType.GND].pin_slots == ("p0",)
    assert REGISTRY[ComponentType.UNSUPPORTED_SYMBOL].v1_simulatable is False


def test_circuit_ir_separates_sketch_and_schematic_geometry():
    ir = CircuitIR(
        image_size=(1024, 768),
        components=[
            ComponentNode(
                id="R1",
                type=ComponentType.RESISTOR,
                refdes="R1",
                sketch_geometry=SketchGeometry(
                    bbox=(100.0, 100.0, 200.0, 140.0),
                    port_coords=[(100.0, 120.0), (200.0, 120.0)],
                    confidence=0.95,
                ),
                schematic_layout=SchematicPlacement(gx=4, gy=2, orientation_deg=0),
                pins=[
                    PinBinding(slot="p0", net_id="N1", confidence=0.95),
                    PinBinding(slot="p1", net_id="0", confidence=0.95),
                ],
                params=ComponentParams(value_si=1000.0, display_value="1kΩ"),
            )
        ],
        nets=[
            NetNode(id="N1", is_ground=False),
            NetNode(id="0", is_ground=True),
        ],
    )
    roundtrip = CircuitIR.model_validate_json(ir.model_dump_json())
    assert roundtrip.components[0].sketch_geometry.bbox == (100.0, 100.0, 200.0, 140.0)
    assert roundtrip.components[0].schematic_layout.gx == 4
    assert NoOpRefiner().refine(roundtrip) == roundtrip


def test_circuit_ir_rejects_unknown_component_type():
    with pytest.raises(ValidationError):
        ComponentNode(
            id="K1",
            type="relay",  # type: ignore[arg-type]
            refdes="K1",
            schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
            pins=[],
            params=ComponentParams(),
        )


def test_v2_registry_and_strict_ir_contracts():
    assert set(V2_REGISTRY.keys()) == set(V2ReservedType)
    assert V2_REGISTRY[V2ReservedType.DIODE].pin_slots == ("anode", "cathode")
    assert V2_REGISTRY[V2ReservedType.BJT_NPN].pin_slots == ("c", "b", "e")
    assert V2_REGISTRY[V2ReservedType.OPAMP].pin_slots == ("in_p", "in_n", "out", "vcc", "vee")
    assert all(not spec.v1_simulatable for spec in V2_REGISTRY.values())

    params_nan = ComponentParams(value_si=float("nan"))
    params_inf = ComponentParams(value_si=float("inf"))
    assert math.isnan(params_nan.value_si)
    assert math.isinf(params_inf.value_si)

    with pytest.raises(ValidationError):
        CircuitIR(image_size=(640, 480), unexpected_field=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ComponentNode(
            id="R1",
            type=ComponentType.RESISTOR,
            refdes="R1",
            schematic_layout=SchematicPlacement(gx=0, gy=0, orientation_deg=0),
            extra_field="nope",  # type: ignore[call-arg]
        )


def test_analysis_models_and_stage_dataclasses():
    assert AnalysisMode.OP.value == "op"
    assert AnalysisMode.AC.value == "ac"
    assert AnalysisMode.BOTH.value == "both"

    cfg = AcSweepConfig()
    assert cfg.f_start_hz == 1.0
    assert cfg.f_stop_hz == 1e6
    assert cfg.pts_per_decade == 50

    erc = ErcReport(
        passed=True,
        diagnostics=[
            ErcDiagnostic(code="OK", severity="warning", message="note"),
        ],
    )
    sim = SimulationResult(
        converged=True,
        erc_report=erc,
        dc_op=DcOpResult(node_voltages={"N1": 5.0}),
        ac_sweep=AcSweepResult(
            freq_hz=[1.0],
            node_traces={"N1": AcTrace(mag_db=[0.0], phase_deg=[0.0], cutoff_hz=[])},
        ),
    )
    assert sim.injected_bleed_nodes == []
    assert sim.elapsed_ms == 0.0

    ir = CircuitIR(
        image_size=(100, 100),
        unresolved_texts=[TextDetection(raw_text="1k", bbox=(0, 0, 10, 10))],
    )
    parsed = ParseResult(
        circuit_ir=ir,
        erc_report=erc,
        xray_artifacts=[XRayArtifact(name="wire", stage="wire", image_b64="", width=10, height=10)],
    )
    assert parsed.timings_ms == {}

    det = RawDetection(ComponentType.RESISTOR, (1.0, 2.0, 3.0, 4.0), 0.9, [(1.0, 3.0, 2)])
    assert det.type == ComponentType.RESISTOR
    assert det.keypoints == [(1.0, 3.0, 2)]

    zeros_rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    zeros_gray = np.zeros((4, 4), dtype=np.uint8)
    img = NormalizedImage(zeros_rgb, zeros_gray, (8, 8), 0.5, False)
    assert img.exif_applied is False

    mask = WireMaskResult(zeros_gray, zeros_gray)
    assert mask.xray_steps == {}

    ocr = OcrResult([TextDetection(raw_text="10k", bbox=(0.0, 0.0, 20.0, 10.0))])
    assert len(ocr.texts) == 1

    refiner: RefinerPort = NoOpRefiner()
    assert refiner.refine(ir) is ir
