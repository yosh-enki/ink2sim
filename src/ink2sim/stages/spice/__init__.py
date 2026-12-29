"""CIR canonicalization, Static Physics ERC, SPICE compilation, and ngspice CLI runner."""

from ink2sim.stages.spice.compiler import (
    CompiledNetlist,
    SpiceNetlistCompiler,
    validate_netlist_closure,
)
from ink2sim.stages.spice.erc import StaticPhysicsErcValidator, find_floating_dc_nets
from ink2sim.stages.spice.ngspice_runner import NgspiceRunner
from ink2sim.stages.spice.raw_parser import (
    RawPlot,
    compute_cutoff_frequencies_hz,
    parse_ngspice_raw,
)

__all__ = [
    "CompiledNetlist",
    "NgspiceRunner",
    "RawPlot",
    "SpiceNetlistCompiler",
    "StaticPhysicsErcValidator",
    "compute_cutoff_frequencies_hz",
    "find_floating_dc_nets",
    "parse_ngspice_raw",
    "validate_netlist_closure",
]
