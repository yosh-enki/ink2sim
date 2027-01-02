"""Engineering value & RefDes parser with context-aware OCR confusion repair.

Supports passive values (``10kΩ``, ``0.1µF``, ``4.7 mH``, ``2.2M``, ``1k``, ``0 Ω``),
DC/AC source specs (``5V``, ``10mA``, ``AC 1V``, ``1V AC 1kHz``, ``5V AC 1V 1kHz``),
standalone RefDes (``R1``, ``C2``, ``L1``, ``V1``, ``Vs``, ``I1``), and combined labels
(``R1=10kΩ``, ``C2 100nF``). Refuses unparseable garbage rather than silently coercing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ink2sim.domain.registry import REGISTRY, ComponentType

_SI_MULTIPLIERS: dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "Meg": 1e6,
    "MEG": 1e6,
    "meg": 1e6,
    "G": 1e9,
}

_REFDES_CORE = (
    r"(?:[RCLVI]\d+[A-Za-z]?|[RCLVI]_[A-Za-z0-9]+"
    r"|Vs|Is|Vin|Vout|Vdc|Vac|Idc|Iac|RL|CL)"
)
_STANDALONE_REFDES_RE = re.compile(rf"^{_REFDES_CORE}$")
_COMBINED_REFDES_RE = re.compile(
    rf"^(?P<refdes>{_REFDES_CORE})(?:\s*[=:]\s*|\s+(?=\S))(?P<rest>.+)$"
)

_MULT_PAT = r"(?:Meg|MEG|meg|[pnuµmkKMG])"
_UNIT_PAT = r"(?:Ω|[Oo][Hh][Mm][Ss]?|[FfHhVvAa]|[Hh][Zz]|R)"
_NUM_LIKE_PAT = r"(?:[0-9lIO]+(?:\.[0-9lIO]*)?|\.[0-9lIO]+)"

_RESISTOR_SUFFIX_RE = re.compile(
    rf"(?<![A-Za-z0-9.])(?P<num>{_NUM_LIKE_PAT})(?P<gap>\s*)(?P<mult>{_MULT_PAT})?[QO](?=\s|$)"
)
_MANTISSA_REPAIR_RE = re.compile(
    rf"(?<![A-Za-z0-9.])(?P<num>{_NUM_LIKE_PAT})(?P<gap>\s*)"
    rf"(?P<suffix>(?:{_MULT_PAT})?{_UNIT_PAT}|{_MULT_PAT})(?=\s|$)"
)

_VALUE_TOKEN_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d*)?|\.\d+)(?:\s*(?P<mult>Meg|MEG|meg|[pnuµmkKMG]))?"
    r"(?:\s*(?P<unit>Ω|[Oo][Hh][Mm][Ss]?|[FfHhVvAa]|[Hh][Zz]|R))?$"
)
_RAW_ITEM_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?:\d+(?:\.\d*)?|\.\d+)"
    r"(?:\s*(?:Meg|MEG|meg|[pnuµmkKMG]))?"
    r"(?:\s*(?:Ω|[Oo][Hh][Mm][Ss]?|[FfHhVvAa]|[Hh][Zz]|R))?(?=\s|$)"
    r"|\b(?:AC|DC|ac|dc)\b"
    r"|\S+"
)

_REPAIR_TABLE = str.maketrans({"O": "0", "l": "1", "I": "1"})
_PENALTY_PER_REPAIR = 0.1
_MAX_PENALTY = 0.5


@dataclass(frozen=True)
class ParsedLabel:
    """Parsed engineering component label and OCR repair provenance."""

    refdes: str | None = None
    value_si: float | None = None
    display_value: str | None = None
    unit: str | None = None
    ac_mag_si: float | None = None
    dc_value_si: float | None = None
    freq_hz: float | None = None
    repaired_from: str | None = None
    confidence_penalty: float = 0.0


@dataclass(frozen=True)
class _ValueToken:
    value_si: float
    unit: str | None
    text: str


def _normalize_unicode_and_space(raw: str) -> str:
    # Standard Unicode equivalences (Ohm sign / Greek mu) are not OCR errors.
    normalized = raw.replace("\u2126", "Ω").replace("\u03bc", "µ")
    return re.sub(r"\s+", " ", normalized).strip()


def _canonicalize_unit(raw_unit: str | None) -> str | None:
    if raw_unit is None:
        return None
    if raw_unit == "Ω" or raw_unit == "R" or raw_unit.lower() in ("ohm", "ohms"):
        return "ohm"
    upper = raw_unit.upper()
    if upper == "HZ":
        return "Hz"
    return upper


def _repair_value_text(
    text: str, component_hint: ComponentType | None
) -> tuple[str, int]:
    """Apply conservative, context-aware OCR character repairs to a value substring."""
    repairs = 0
    repaired = text

    if component_hint == ComponentType.RESISTOR:

        def _replace_resistor_suffix(match: re.Match[str]) -> str:
            nonlocal repairs
            repairs += 1
            mult = match.group("mult") or ""
            return f"{match.group('num')}{match.group('gap')}{mult}Ω"

        repaired = _RESISTOR_SUFFIX_RE.sub(_replace_resistor_suffix, repaired)

    def _replace_mantissa(match: re.Match[str]) -> str:
        nonlocal repairs
        num = match.group("num")
        # Require either a digit or length >= 2 so short words like "IF"/"OK"/"In" never convert.
        if not any(ch.isdigit() for ch in num) and len(num) < 2:
            return match.group(0)
        fixed_num = num.translate(_REPAIR_TABLE)
        delta = sum(1 for a, b in zip(num, fixed_num, strict=True) if a != b)
        if delta == 0:
            return match.group(0)
        repairs += delta
        return f"{fixed_num}{match.group('gap')}{match.group('suffix')}"

    repaired = _MANTISSA_REPAIR_RE.sub(_replace_mantissa, repaired)
    return repaired, repairs


def _parse_value_token(token: str) -> _ValueToken | None:
    match = _VALUE_TOKEN_RE.match(token)
    if match is None:
        return None
    base = float(match.group("num"))
    mult_str = match.group("mult")
    mult = _SI_MULTIPLIERS[mult_str] if mult_str is not None else 1.0
    unit = _canonicalize_unit(match.group("unit"))
    return _ValueToken(value_si=base * mult, unit=unit, text=token)


def _tokenize_spec(text: str) -> list[str | _ValueToken] | None:
    items: list[str | _ValueToken] = []
    for match in _RAW_ITEM_RE.finditer(text):
        raw_item = match.group(0).strip()
        upper = raw_item.upper()
        if upper in ("AC", "DC"):
            items.append(upper)
            continue
        val_tok = _parse_value_token(raw_item)
        if val_tok is None:
            return None
        items.append(val_tok)
    return items if items else None


def _is_source_unit_ok(tok: _ValueToken) -> bool:
    return tok.unit in (None, "V", "A")


def _parse_spec_tokens(
    items: list[str | _ValueToken],
    display_value: str,
    component_hint: ComponentType | None,
) -> dict[str, float | str | None] | None:
    n = len(items)

    # Single token: passive value, bare source magnitude, or standalone frequency.
    if n == 1 and isinstance(items[0], _ValueToken):
        tok = items[0]
        if tok.unit == "Hz":
            return {
                "value_si": tok.value_si,
                "display_value": display_value,
                "unit": "Hz",
                "ac_mag_si": None,
                "dc_value_si": None,
                "freq_hz": tok.value_si,
            }
        dc_val: float | None = None
        ac_val: float | None = None
        if tok.unit in ("V", "A"):
            if component_hint in (ComponentType.VAC, ComponentType.IAC):
                ac_val = tok.value_si
            else:
                dc_val = tok.value_si
        return {
            "value_si": tok.value_si,
            "display_value": display_value,
            "unit": tok.unit,
            "ac_mag_si": ac_val,
            "dc_value_si": dc_val,
            "freq_hz": None,
        }

    # Explicit DC only: "DC 5V" or "5V DC".
    if n == 2 and "DC" in items:
        other = items[1] if items[0] == "DC" else items[0]
        if isinstance(other, _ValueToken) and _is_source_unit_ok(other):
            return {
                "value_si": other.value_si,
                "display_value": display_value,
                "unit": other.unit,
                "ac_mag_si": None,
                "dc_value_si": other.value_si,
                "freq_hz": None,
            }
        return None

    # Explicit AC only: "AC 1V", "1V AC", "AC 1V 1kHz", "1V AC 1kHz".
    if n in (2, 3) and "DC" not in items and "AC" in items:
        ac_idx = items.index("AC")
        mag_tok: _ValueToken | None = None
        freq_tok: _ValueToken | None = None
        if n == 2:
            other = items[1] if ac_idx == 0 else items[0]
            if isinstance(other, _ValueToken) and _is_source_unit_ok(other):
                mag_tok = other
        elif (
            ac_idx == 0
            and isinstance(items[1], _ValueToken)
            and isinstance(items[2], _ValueToken)
        ):
            if _is_source_unit_ok(items[1]) and items[2].unit == "Hz":
                mag_tok, freq_tok = items[1], items[2]
        elif (
            ac_idx == 1
            and isinstance(items[0], _ValueToken)
            and isinstance(items[2], _ValueToken)
        ):
            if _is_source_unit_ok(items[0]) and items[2].unit == "Hz":
                mag_tok, freq_tok = items[0], items[2]
        if mag_tok is None:
            return None
        return {
            "value_si": mag_tok.value_si,
            "display_value": display_value,
            "unit": mag_tok.unit,
            "ac_mag_si": mag_tok.value_si,
            "dc_value_si": None,
            "freq_hz": freq_tok.value_si if freq_tok is not None else None,
        }

    # Combined DC + AC: "[DC] <dc_tok> AC <ac_tok> [<freq_tok>]".
    idx = 0
    if items[idx] == "DC":
        idx += 1
    if (
        idx + 2 < n
        and isinstance(items[idx], _ValueToken)
        and items[idx + 1] == "AC"
        and isinstance(items[idx + 2], _ValueToken)
    ):
        dc_tok = items[idx]
        ac_tok = items[idx + 2]
        remaining = n - (idx + 3)
        freq_tok = None
        if remaining == 1 and isinstance(items[idx + 3], _ValueToken):
            cand = items[idx + 3]
            if cand.unit != "Hz":
                return None
            freq_tok = cand
        elif remaining != 0:
            return None
        if not (_is_source_unit_ok(dc_tok) and _is_source_unit_ok(ac_tok)):
            return None
        if dc_tok.unit is not None and ac_tok.unit is not None and dc_tok.unit != ac_tok.unit:
            return None
        unit = dc_tok.unit or ac_tok.unit
        return {
            "value_si": dc_tok.value_si,
            "display_value": display_value,
            "unit": unit,
            "ac_mag_si": ac_tok.value_si,
            "dc_value_si": dc_tok.value_si,
            "freq_hz": freq_tok.value_si if freq_tok is not None else None,
        }

    return None


def parse_engineering_label(
    raw_text: str, component_hint: ComponentType | None = None
) -> ParsedLabel:
    """Parse an OCR engineering label into typed SI fields without guessing garbage."""
    normalized = _normalize_unicode_and_space(raw_text)
    if not normalized:
        return ParsedLabel()

    if _STANDALONE_REFDES_RE.match(normalized):
        return ParsedLabel(refdes=normalized)

    refdes: str | None = None
    value_part = normalized
    combined_match = _COMBINED_REFDES_RE.match(normalized)
    if combined_match is not None:
        refdes = combined_match.group("refdes")
        value_part = combined_match.group("rest").strip()

    repaired_value, repair_count = _repair_value_text(value_part, component_hint)
    items = _tokenize_spec(repaired_value)
    if items is None:
        return ParsedLabel()

    spec = _parse_spec_tokens(items, repaired_value, component_hint)
    if spec is None:
        return ParsedLabel()

    repaired_from = raw_text if repair_count > 0 else None
    confidence_penalty = (
        min(_MAX_PENALTY, _PENALTY_PER_REPAIR * repair_count) if repair_count > 0 else 0.0
    )
    return ParsedLabel(
        refdes=refdes,
        value_si=spec["value_si"],  # type: ignore[arg-type]
        display_value=spec["display_value"],  # type: ignore[arg-type]
        unit=spec["unit"],  # type: ignore[arg-type]
        ac_mag_si=spec["ac_mag_si"],  # type: ignore[arg-type]
        dc_value_si=spec["dc_value_si"],  # type: ignore[arg-type]
        freq_hz=spec["freq_hz"],  # type: ignore[arg-type]
        repaired_from=repaired_from,
        confidence_penalty=confidence_penalty,
    )


def score_engineering_grammar(
    raw_text: str,
    component_hint: ComponentType | None = None,
) -> float:
    """Return a grammar validity score in ``[0.0, 1.0]`` for OCR beam reranking.

    Returns ``1.0`` for strictly valid engineering labels (zero OCR character repairs),
    ``max(0.0, 1.0 - confidence_penalty)`` for labels valid only via conservative repair,
    and ``0.0`` for unparseable/empty strings so garbage is never silently coerced.
    """
    parsed = parse_engineering_label(raw_text, component_hint=component_hint)
    has_value = any(
        val is not None
        for val in (parsed.value_si, parsed.dc_value_si, parsed.ac_mag_si, parsed.freq_hz)
    )
    if parsed.refdes is None and not has_value:
        return 0.0
    if parsed.confidence_penalty <= 0.0:
        return 1.0
    return max(0.0, 1.0 - parsed.confidence_penalty)


_OHM_UNIT_ALIASES: frozenset[str] = frozenset({"Ω", "ohm", "R"})
_PASSIVE_VALUE_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.RESISTOR, ComponentType.INDUCTOR, ComponentType.CAPACITOR}
)
_AC_SOURCE_VALUE_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.VAC, ComponentType.IAC}
)
_DC_SOURCE_VALUE_TYPES: frozenset[ComponentType] = frozenset(
    {ComponentType.VDC, ComponentType.IDC}
)


def score_component_conditioned_grammar(
    raw_text: str,
    component_type: ComponentType,
    *,
    require_ac: bool = False,
) -> float:
    """Return a strict value-grammar score in ``[0.0, 1.0]`` conditioned on ``component_type``.

    Unlike unconditioned ``score_engineering_grammar``, this rejects standalone RefDes labels,
    incompatible units (e.g., ``F`` on an inductor), bare unitless numbers on non-resistors,
    and DC-only labels when ``require_ac=True`` or for AC source types.
    """
    spec = REGISTRY[component_type]
    if not spec.v1_simulatable or spec.spice_prefix is None:
        return 0.0

    parsed = parse_engineering_label(raw_text, component_hint=component_type)

    if parsed.refdes is not None and parsed.refdes[0].upper() != spec.spice_prefix.upper():
        return 0.0

    if parsed.unit is None:
        if component_type != ComponentType.RESISTOR:
            return 0.0
    else:
        if parsed.unit == "ohm":
            unit_ok = any(a in _OHM_UNIT_ALIASES for a in spec.allowed_units)
        else:
            unit_ok = parsed.unit in spec.allowed_units
        if not unit_ok:
            return 0.0

    if component_type in _PASSIVE_VALUE_TYPES:
        val = parsed.value_si
        if val is None or not math.isfinite(val) or val <= 0.0:
            return 0.0
    elif component_type in _AC_SOURCE_VALUE_TYPES or require_ac:
        ac_val = parsed.ac_mag_si
        if ac_val is None or not math.isfinite(ac_val) or ac_val <= 0.0:
            return 0.0
    elif component_type in _DC_SOURCE_VALUE_TYPES:
        dc_val = parsed.dc_value_si
        if dc_val is None or not math.isfinite(dc_val):
            return 0.0
    else:
        return 0.0

    if parsed.confidence_penalty <= 0.0:
        return 1.0
    return max(0.0, 1.0 - parsed.confidence_penalty)
