import math

import pytest

from ink2sim.domain.ir import TextDetection
from ink2sim.domain.registry import ComponentType
from ink2sim.ports.stages import AssociatorPort, RawDetection
from ink2sim.stages.association.grammar import parse_engineering_label
from ink2sim.stages.association.hungarian_associator import HungarianAssociator


def test_grammar_parses_si_units_ac_labels_and_repairs_ocr_confusions():
    p1 = parse_engineering_label("10kΩ")
    assert math.isclose(p1.value_si, 10_000.0) and p1.unit == "ohm"

    p2 = parse_engineering_label("0.1µF")
    assert math.isclose(p2.value_si, 1e-7) and p2.unit == "F"

    p3 = parse_engineering_label("4.7 mH")
    assert math.isclose(p3.value_si, 4.7e-3) and p3.unit == "H"

    p4 = parse_engineering_label("lO kQ", component_hint=ComponentType.RESISTOR)
    assert math.isclose(p4.value_si, 10_000.0) and p4.confidence_penalty > 0.0

    p5 = parse_engineering_label("5V AC 1V 1kHz")
    assert math.isclose(p5.dc_value_si, 5.0)
    assert math.isclose(p5.ac_mag_si, 1.0)
    assert math.isclose(p5.freq_hz, 1000.0)


def test_hungarian3_enforces_category_consistency_alignment_and_uniqueness():
    # Resistor at x=200, Capacitor at x=260; "10uF" sits slightly closer to Resistor (x=225)
    # "1kΩ" sits at x=190. Category consistency must assign 10uF -> Capacitor, 1kΩ -> Resistor!
    comps = [
        RawDetection(
            type=ComponentType.RESISTOR,
            bbox=(180, 100, 220, 140),
            confidence=0.95,
            keypoints=[],
        ),
        RawDetection(
            type=ComponentType.CAPACITOR,
            bbox=(250, 100, 290, 140),
            confidence=0.95,
            keypoints=[],
        ),
    ]
    texts = [
        TextDetection(raw_text="10uF", bbox=(215, 145, 245, 165), confidence=0.92),
        TextDetection(raw_text="1kΩ", bbox=(175, 70, 215, 92), confidence=0.94),
        TextDetection(raw_text="R1", bbox=(175, 145, 200, 165), confidence=0.96),
        TextDetection(
            raw_text="999kΩ", bbox=(800, 800, 860, 830), confidence=0.90
        ),  # too far -> unresolved
    ]
    matched, unresolved = HungarianAssociator(mode="hungarian3").associate(comps, texts)
    r_texts = {t.raw_text for t in matched[0]}
    c_texts = {t.raw_text for t in matched[1]}
    assert r_texts == {"1kΩ", "R1"}
    assert c_texts == {"10uF"}
    assert [u.raw_text for u in unresolved] == ["999kΩ"]


def test_grammar_preserves_zero_ohm_for_erc_invalid_value():
    for raw in ("0 Ω", "0Ω"):
        parsed = parse_engineering_label(raw)
        assert parsed.value_si == 0.0
        assert parsed.unit == "ohm"
        assert parsed.repaired_from is None
        assert parsed.confidence_penalty == 0.0


@pytest.mark.parametrize(
    ("raw", "expected_val", "expected_unit"),
    [
        ("10pF", 10e-12, "F"),
        ("100nF", 100e-9, "F"),
        ("47uH", 47e-6, "H"),
        ("4.7µF", 4.7e-6, "F"),
        ("2.2μH", 2.2e-6, "H"),
        ("10mΩ", 10e-3, "ohm"),
        ("10mA", 10e-3, "A"),
        ("1k", 1e3, None),
        ("1KΩ", 1e3, "ohm"),
        ("2.2M", 2.2e6, None),
        ("4.7MegΩ", 4.7e6, "ohm"),
        ("1MEGΩ", 1e6, "ohm"),
        ("1GΩ", 1e9, "ohm"),
    ],
)
def test_grammar_si_multipliers_respect_case(raw, expected_val, expected_unit):
    parsed = parse_engineering_label(raw)
    assert parsed.value_si is not None
    assert math.isclose(parsed.value_si, expected_val, rel_tol=1e-9)
    assert parsed.unit == expected_unit
    assert parsed.confidence_penalty == 0.0


def test_grammar_sources_and_component_hint_routing():
    ac_first = parse_engineering_label("AC 1V")
    assert ac_first.ac_mag_si == 1.0
    assert ac_first.dc_value_si is None
    assert ac_first.value_si == 1.0
    assert ac_first.unit == "V"

    ac_second = parse_engineering_label("1V AC")
    assert ac_second.ac_mag_si == 1.0
    assert ac_second.dc_value_si is None
    assert ac_second.value_si == 1.0
    assert ac_second.unit == "V"

    ac_freq = parse_engineering_label("1V AC 1kHz")
    assert ac_freq.ac_mag_si == 1.0
    assert ac_freq.dc_value_si is None
    assert ac_freq.freq_hz == 1000.0
    assert ac_freq.unit == "V"

    iac_explicit = parse_engineering_label("10mA AC")
    assert math.isclose(iac_explicit.ac_mag_si, 0.01)
    assert iac_explicit.dc_value_si is None
    assert iac_explicit.unit == "A"

    bare_v_default = parse_engineering_label("5V")
    assert bare_v_default.dc_value_si == 5.0
    assert bare_v_default.ac_mag_si is None
    assert bare_v_default.value_si == 5.0

    bare_v_vac = parse_engineering_label("1V", component_hint=ComponentType.VAC)
    assert bare_v_vac.ac_mag_si == 1.0
    assert bare_v_vac.dc_value_si is None
    assert bare_v_vac.value_si == 1.0

    bare_i_default = parse_engineering_label("10mA")
    assert math.isclose(bare_i_default.dc_value_si, 0.01)
    assert bare_i_default.ac_mag_si is None

    bare_i_iac = parse_engineering_label("10mA", component_hint=ComponentType.IAC)
    assert math.isclose(bare_i_iac.ac_mag_si, 0.01)
    assert bare_i_iac.dc_value_si is None
    assert math.isclose(bare_i_iac.value_si, 0.01)


def test_grammar_combined_and_standalone_refdes_and_garbage_refusal():
    combined_r = parse_engineering_label("R1=10kΩ")
    assert combined_r.refdes == "R1"
    assert math.isclose(combined_r.value_si, 10_000.0)
    assert combined_r.unit == "ohm"
    assert combined_r.display_value == "10kΩ"

    combined_c = parse_engineering_label("C2 100nF")
    assert combined_c.refdes == "C2"
    assert math.isclose(combined_c.value_si, 100e-9)
    assert combined_c.unit == "F"

    for ref in ("R1", "C2", "L1", "V1", "Vs", "I1"):
        parsed = parse_engineering_label(ref)
        assert parsed.refdes == ref
        assert parsed.value_si is None
        assert parsed.unit is None
        assert parsed.repaired_from is None
        assert parsed.confidence_penalty == 0.0

    for garbage in ("", "   ", "???", "hello", "R1=xyz", "foo 10kΩ", "AC"):
        parsed = parse_engineering_label(garbage)
        assert parsed.refdes is None
        assert parsed.value_si is None
        assert parsed.ac_mag_si is None
        assert parsed.dc_value_si is None
        assert parsed.freq_hz is None


def test_grammar_ocr_repair_is_context_aware_for_resistor_suffix():
    # Without RESISTOR hint, trailing Q/O must NOT be repaired to ohm (or mangled to 0).
    for raw in ("10kQ", "10kO", "10O", "lO kQ"):
        no_hint = parse_engineering_label(raw)
        assert no_hint.unit != "ohm"
        assert no_hint.value_si is None

        cap_hint = parse_engineering_label(raw, component_hint=ComponentType.CAPACITOR)
        assert cap_hint.unit != "ohm"
        assert cap_hint.value_si is None

    # With RESISTOR hint, trailing Q/O repairs to ohm with provenance & penalty.
    repaired_q = parse_engineering_label("10kQ", component_hint=ComponentType.RESISTOR)
    assert math.isclose(repaired_q.value_si, 10_000.0)
    assert repaired_q.unit == "ohm"
    assert repaired_q.repaired_from == "10kQ"
    assert repaired_q.confidence_penalty > 0.0

    repaired_o = parse_engineering_label("10kO", component_hint=ComponentType.RESISTOR)
    assert math.isclose(repaired_o.value_si, 10_000.0)
    assert repaired_o.unit == "ohm"
    assert repaired_o.repaired_from == "10kO"
    assert repaired_o.confidence_penalty > 0.0

    repaired_plain_o = parse_engineering_label("10O", component_hint=ComponentType.RESISTOR)
    assert math.isclose(repaired_plain_o.value_si, 10.0)
    assert repaired_plain_o.unit == "ohm"
    assert repaired_plain_o.repaired_from == "10O"
    assert repaired_plain_o.confidence_penalty > 0.0

    repaired_num = parse_engineering_label("I00nF")
    assert math.isclose(repaired_num.value_si, 100e-9)
    assert repaired_num.unit == "F"
    assert repaired_num.repaired_from == "I00nF"
    assert repaired_num.confidence_penalty > 0.0


def test_associator_port_conformance_and_validation():
    assoc = HungarianAssociator()
    assert isinstance(assoc, AssociatorPort)

    with pytest.raises(ValueError):
        HungarianAssociator(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HungarianAssociator(scale_alpha=0.0)


def test_nearest_vs_hungarian3_ablation_and_uniqueness():
    comps = [
        RawDetection(type=ComponentType.RESISTOR, bbox=(180, 100, 220, 140)),
        RawDetection(type=ComponentType.CAPACITOR, bbox=(250, 100, 290, 140)),
    ]
    texts = [
        TextDetection(raw_text="10uF", bbox=(215, 145, 245, 165)),
        TextDetection(raw_text="1kΩ", bbox=(175, 70, 215, 92)),
        TextDetection(raw_text="22kΩ", bbox=(175, 145, 215, 165)),
    ]
    nearest_matched, nearest_unres = HungarianAssociator(mode="nearest").associate(comps, texts)
    # Nearest baseline ignores category and uniqueness, dumping all 3 labels onto Resistor.
    assert {t.raw_text for t in nearest_matched[0]} == {"10uF", "1kΩ", "22kΩ"}
    assert nearest_matched[1] == []
    assert nearest_unres == []

    h3_matched, h3_unres = HungarianAssociator(mode="hungarian3").associate(comps, texts)
    assert len(h3_matched[0]) == 1
    assert {t.raw_text for t in h3_matched[0]} in ({"1kΩ"}, {"22kΩ"})
    assert {t.raw_text for t in h3_matched[1]} == {"10uF"}
    assert len(h3_unres) == 1


def test_hungarian3_combined_label_fills_both_slots_and_skips_structural():
    comps = [
        RawDetection(type=ComponentType.JUNCTION, bbox=(100, 100, 110, 110)),
        RawDetection(type=ComponentType.RESISTOR, bbox=(180, 100, 220, 140)),
        RawDetection(type=ComponentType.CROSSOVER, bbox=(240, 100, 250, 110)),
        RawDetection(type=ComponentType.TEXT, bbox=(180, 70, 230, 92)),
    ]
    texts = [
        TextDetection(raw_text="R1=10kΩ", bbox=(175, 70, 225, 92)),
        TextDetection(raw_text="R1", bbox=(175, 145, 200, 165)),
        TextDetection(raw_text="4.7kΩ", bbox=(175, 170, 220, 192)),
        TextDetection(raw_text="???", bbox=(180, 145, 210, 165)),
    ]
    matched, unresolved = HungarianAssociator(mode="hungarian3").associate(comps, texts)
    assert list(matched.keys()) == [1]
    assert [t.raw_text for t in matched[1]] == ["R1=10kΩ"]
    assert {u.raw_text for u in unresolved} == {"R1", "4.7kΩ", "???"}


def test_hungarian3_category_hard_rejections_and_per_pair_ocr_hint():
    # Space unrelated components far apart (> scale_alpha * max(tw, th)) to isolate hard rejects.
    comps = [
        RawDetection(type=ComponentType.RESISTOR, bbox=(100, 100, 140, 140)),
        RawDetection(type=ComponentType.CAPACITOR, bbox=(500, 100, 540, 140)),
        RawDetection(type=ComponentType.VDC, bbox=(900, 100, 940, 140)),
        RawDetection(type=ComponentType.IDC, bbox=(1300, 100, 1340, 140)),
        # Adjacent R+C pair to test cross-component rejection of R1 and per-pair RESISTOR OCR hint.
        RawDetection(type=ComponentType.RESISTOR, bbox=(100, 400, 140, 440)),
        RawDetection(type=ComponentType.CAPACITOR, bbox=(200, 400, 240, 440)),
        RawDetection(type=ComponentType.GND, bbox=(1700, 100, 1740, 140)),
    ]
    texts = [
        TextDetection(raw_text="10mH", bbox=(102, 145, 138, 165)),  # H on R -> reject
        TextDetection(raw_text="100Ω", bbox=(502, 145, 538, 165)),  # ohm on C -> reject
        TextDetection(raw_text="10mA", bbox=(902, 145, 938, 165)),  # A on VDC -> reject
        TextDetection(raw_text="5V", bbox=(1302, 145, 1338, 165)),  # V on IDC -> reject
        TextDetection(raw_text="R1", bbox=(202, 370, 230, 390)),  # R1 closer to C -> must bind R
        TextDetection(raw_text="lO kQ", bbox=(150, 370, 190, 390)),  # needs per-pair RESISTOR hint
        TextDetection(raw_text="100", bbox=(1702, 145, 1738, 165)),  # bare value on GND -> reject
    ]
    matched, unresolved = HungarianAssociator(mode="hungarian3").associate(comps, texts)
    assert matched[0] == []
    assert matched[1] == []
    assert matched[2] == []
    assert matched[3] == []
    assert {t.raw_text for t in matched[4]} == {"lO kQ", "R1"}
    assert matched[5] == []
    assert matched[6] == []
    assert {u.raw_text for u in unresolved} == {"10mH", "100Ω", "10mA", "5V", "100"}


def test_grammar_ohm_words_and_short_english_words_not_corrupted():
    for raw, expected in (("10Ohm", 10.0), ("10kohm", 10_000.0), ("4.7 ohms", 4.7)):
        parsed = parse_engineering_label(raw)
        assert parsed.value_si is not None
        assert math.isclose(parsed.value_si, expected)
        assert parsed.unit == "ohm"
        assert parsed.repaired_from is None
        assert parsed.confidence_penalty == 0.0

    for word in ("IF", "OK", "In", "OH"):
        parsed = parse_engineering_label(word)
        assert parsed.value_si is None
        assert parsed.refdes is None
        assert parsed.repaired_from is None


def test_hungarian3_prefers_vac_for_explicit_ac_label():
    comps = [
        RawDetection(type=ComponentType.VDC, bbox=(100, 100, 140, 140)),
        RawDetection(type=ComponentType.VAC, bbox=(180, 100, 220, 140)),
    ]
    # Equidistant from VDC (120, 120) and VAC (200, 120)
    texts = [TextDetection(raw_text="AC 1V", bbox=(140, 150, 180, 170))]
    matched, unresolved = HungarianAssociator(mode="hungarian3").associate(comps, texts)
    assert matched[0] == []
    assert [t.raw_text for t in matched[1]] == ["AC 1V"]
    assert unresolved == []


def test_hungarian3_alignment_bonus_and_empty_inputs():
    # R0 at (120, 120): text at (120, 160) -> dist=40, H-aligned.
    # R1 at (145, 187): text at (120, 160) -> dist=36.8, diagonal (not H/V aligned).
    comps = [
        RawDetection(type=ComponentType.RESISTOR, bbox=(100, 100, 140, 140)),
        RawDetection(type=ComponentType.RESISTOR, bbox=(125, 167, 165, 207)),
    ]
    texts = [TextDetection(raw_text="1kΩ", bbox=(105, 150, 135, 170))]
    matched, unresolved = HungarianAssociator(mode="hungarian3").associate(comps, texts)
    assert [t.raw_text for t in matched[0]] == ["1kΩ"]
    assert matched[1] == []
    assert unresolved == []

    # Empty input cases
    assert HungarianAssociator().associate([], []) == ({}, [])
    sample_text = TextDetection(raw_text="10kΩ", bbox=(0, 0, 40, 20))
    assert HungarianAssociator().associate([], [sample_text]) == ({}, [sample_text])
    assert HungarianAssociator().associate(comps[:1], []) == ({0: []}, [])
    junction_only = [RawDetection(type=ComponentType.JUNCTION, bbox=(10, 10, 20, 20))]
    assert HungarianAssociator().associate(junction_only, [sample_text]) == ({}, [sample_text])


def test_hungarian3_edge_scale_mode_recovers_short_label_near_large_component():
    # Large voltage source (100x100, diag=141.4) with short RefDes "V1" (18x16) placed 14px
    # above its top edge. Centroid distance is ~72px, which fails centroid mode (4.0 * 18 = 72,
    # make gap 18px -> centroid_dist = 76 > 72), while edge distance is 18px << 1.2 * 141.4.
    comps = [
        RawDetection(type=ComponentType.VDC, bbox=(100.0, 100.0, 200.0, 200.0)),
    ]
    short_label = TextDetection(raw_text="V1", bbox=(141.0, 66.0, 159.0, 82.0), confidence=0.98)
    far_label = TextDetection(raw_text="5V", bbox=(500.0, 500.0, 530.0, 520.0), confidence=0.98)

    # Centroid mode (default E0/S1 behavior) rejects short "V1" due to tiny text bbox width.
    c_matched, c_unres = HungarianAssociator(
        mode="hungarian3", scale_mode="centroid", scale_alpha=4.0
    ).associate(comps, [short_label, far_label])
    assert c_matched[0] == []
    assert {u.raw_text for u in c_unres} == {"V1", "5V"}

    # Edge mode normalizes edge-to-edge distance by max(comp_diag, text_size), recovering "V1"
    # while still rejecting genuinely distant labels.
    e_matched, e_unres = HungarianAssociator(
        mode="hungarian3", scale_mode="edge", scale_alpha=1.2
    ).associate(comps, [short_label, far_label])
    assert [t.raw_text for t in e_matched[0]] == ["V1"]
    assert [u.raw_text for u in e_unres] == ["5V"]


def test_hungarian3_edge_scale_mode_prefers_closer_edge_over_smaller_centroid_and_validates():
    # Large resistor (120x60: x=100..220, y=100..160) vs small resistor (20x20: x=260..280).
    # Text "10kΩ" at x=226..246 sits 6px from large edge vs 14px from small edge,
    # even though its centroid (236, 130) is closer to small center (270, 130; d=34)
    # than large center (160, 130; d=76).
    comps = [
        RawDetection(type=ComponentType.RESISTOR, bbox=(100.0, 100.0, 220.0, 160.0)),
        RawDetection(type=ComponentType.RESISTOR, bbox=(260.0, 120.0, 280.0, 140.0)),
    ]
    texts = [TextDetection(raw_text="10kΩ", bbox=(226.0, 122.0, 246.0, 138.0), confidence=0.95)]

    e_matched, e_unres = HungarianAssociator(
        mode="hungarian3", scale_mode="edge", scale_alpha=1.6
    ).associate(comps, texts)
    assert [t.raw_text for t in e_matched[0]] == ["10kΩ"]
    assert e_matched[1] == []
    assert e_unres == []

    # Invalid scale_mode raises ValueError.
    with pytest.raises(ValueError, match="scale_mode"):
        HungarianAssociator(scale_mode="invalid")  # type: ignore[arg-type]


def test_score_engineering_grammar_distinguishes_valid_repaired_and_invalid():
    from ink2sim.stages.association.grammar import score_engineering_grammar

    # Strictly valid engineering labels score 1.0.
    for valid in ("470nF", "10kΩ", "4.7 mH", "5V AC", "10mA AC", "R1", "V1", "R1=10kΩ"):
        assert score_engineering_grammar(valid) == pytest.approx(1.0)

    # Valid only via conservative OCR repair scores strictly between 0 and 1.
    repaired_score = score_engineering_grammar("I00nF")
    assert 0.0 < repaired_score < 1.0

    # Invalid / unparseable labels score 0.0 (never silently accepted).
    for invalid in ("", "   ", "470FF", "10mm AC", "ImA ACC", "???", "AC", "XYZ"):
        assert score_engineering_grammar(invalid) == 0.0
