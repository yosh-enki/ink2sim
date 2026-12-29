"""Binary ``ngspice`` ``.raw`` parser and Bode ``-3 dB`` cutoff detector."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

_BINARY_MARKER_RE = re.compile(rb"(?:^|\n)Binary:\r?\n")
_VALUES_MARKER_RE = re.compile(rb"(?:^|\n)Values:\r?\n")


@dataclass(frozen=True)
class RawPlot:
    """Single plot decoded from a binary ``ngspice`` ``.raw`` output stream."""

    plotname: str
    flags: str
    variables: list[tuple[str, str]]
    data: dict[str, np.ndarray]


def _parse_header(header_text: str) -> tuple[str, str, int, int, list[tuple[str, str]]]:
    plotname = ""
    flags = ""
    n_vars: int | None = None
    n_points: int | None = None
    variables: list[tuple[str, str]] = []
    in_variables = False

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if in_variables:
            tokens = line.split()
            if len(tokens) < 3:
                raise ValueError(f"Malformed variable entry in .raw header: {raw_line!r}")
            variables.append((tokens[1], tokens[2]))
            continue

        lower = line.lower()
        if lower.startswith("plotname:"):
            plotname = line.split(":", 1)[1].strip()
        elif lower.startswith("flags:"):
            flags = line.split(":", 1)[1].strip()
        elif lower.startswith("no. variables:"):
            n_vars = int(line.split(":", 1)[1].strip())
        elif lower.startswith("no. points:"):
            n_points = int(line.split(":", 1)[1].strip())
        elif lower.startswith("variables:"):
            in_variables = True

    if n_vars is None or n_points is None:
        raise ValueError("Missing 'No. Variables' or 'No. Points' in .raw header.")
    if n_vars < 0 or n_points < 0:
        raise ValueError(f"Invalid .raw dimensions: n_vars={n_vars}, n_points={n_points}.")
    if n_points < 1:
        raise ValueError(f"Empty .raw plot (0 points): '{plotname}'.")
    if len(variables) != n_vars:
        raise ValueError(
            f"Expected {n_vars} variables in .raw header, found {len(variables)}."
        )
    return plotname, flags, n_vars, n_points, variables


def parse_ngspice_raw(raw_bytes: bytes) -> list[RawPlot]:
    """Parse one or more binary plots (little-endian ``float64`` or ``complex128``)."""
    plots: list[RawPlot] = []
    pos = 0
    total_len = len(raw_bytes)

    while pos < total_len:
        while pos < total_len and raw_bytes[pos : pos + 1] in (b" ", b"\t", b"\r", b"\n"):
            pos += 1
        if pos >= total_len:
            break

        bin_match = _BINARY_MARKER_RE.search(raw_bytes, pos)
        val_match = _VALUES_MARKER_RE.search(raw_bytes, pos)
        if val_match is not None and (bin_match is None or val_match.start() < bin_match.start()):
            raise ValueError("Only binary ngspice .raw files are supported (got ASCII 'Values:').")
        if bin_match is None:
            raise ValueError("Missing 'Binary:' section marker in ngspice .raw data.")

        header_text = raw_bytes[pos : bin_match.start()].decode("utf-8", errors="replace")
        data_start = bin_match.end()
        plotname, flags, n_vars, n_points, variables = _parse_header(header_text)

        flag_tokens = flags.lower().split()
        if "complex" in flag_tokens:
            dtype = np.dtype("<c16")
        elif "real" in flag_tokens:
            dtype = np.dtype("<f8")
        else:
            raise ValueError(f"Unsupported .raw plot flags: {flags!r}")

        element_count = n_vars * n_points
        payload_len = element_count * dtype.itemsize
        if data_start + payload_len > total_len:
            raise ValueError(
                f"Truncated binary .raw payload for plot '{plotname}': "
                f"expected {payload_len} bytes, got {total_len - data_start}."
            )

        matrix = np.frombuffer(
            raw_bytes, dtype=dtype, count=element_count, offset=data_start
        ).reshape((n_points, n_vars))
        data = {name: matrix[:, idx].copy() for idx, (name, _var_type) in enumerate(variables)}
        plots.append(
            RawPlot(
                plotname=plotname,
                flags=flags,
                variables=variables,
                data=data,
            )
        )
        pos = data_start + payload_len

    if not plots:
        raise ValueError("No plots found in ngspice .raw bytes.")
    return plots


def compute_cutoff_frequencies_hz(freq_hz: np.ndarray, mag_db: np.ndarray) -> list[float]:
    """Find ``-3 dB`` crossings (Hz) relative to max passband gain using log-freq interpolation."""
    freq = np.asarray(freq_hz, dtype=np.float64)
    mag = np.asarray(mag_db, dtype=np.float64)
    if freq.size < 2 or mag.size != freq.size:
        return []

    valid = np.isfinite(freq) & (freq > 0.0) & np.isfinite(mag)
    freq = freq[valid]
    mag = mag[valid]
    if freq.size < 2:
        return []

    order = np.argsort(freq, kind="mergesort")
    freq = freq[order]
    mag = mag[order]

    target_db = float(np.max(mag)) - 3.0
    diff = mag - target_db
    cutoffs: list[float] = []

    n = diff.size
    i = 0
    while i < n - 1:
        d0 = float(diff[i])
        d1 = float(diff[i + 1])
        if d0 * d1 < 0.0:
            t = -d0 / (d1 - d0)
            log_f = math.log10(float(freq[i])) + t * (
                math.log10(float(freq[i + 1])) - math.log10(float(freq[i]))
            )
            cutoffs.append(10.0**log_f)
            i += 1
        elif d1 == 0.0 and d0 != 0.0:
            j = i + 1
            while j < n and diff[j] == 0.0:
                j += 1
            if j < n and float(diff[j]) * d0 < 0.0:
                mid = (i + 1 + j - 1) / 2.0
                lo = int(math.floor(mid))
                hi = int(math.ceil(mid))
                if lo == hi:
                    cutoffs.append(float(freq[lo]))
                else:
                    log_f = 0.5 * (math.log10(float(freq[lo])) + math.log10(float(freq[hi])))
                    cutoffs.append(10.0**log_f)
            i = j
        else:
            i += 1

    return cutoffs
