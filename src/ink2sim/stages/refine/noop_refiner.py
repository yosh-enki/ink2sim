"""Default v1 no-op refiner preserving the RefinerPort hook for future local VLMs."""

from __future__ import annotations

from ink2sim.domain.ir import CircuitIR


class NoOpRefiner:
    """Returns the input CircuitIR unmodified."""

    def refine(self, circuit_ir: CircuitIR) -> CircuitIR:
        return circuit_ir
