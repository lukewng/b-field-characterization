"""Abstract instrument interfaces."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Stage(Protocol):
    """A 1D motorised stage with positions in millimetres."""

    min_mm: float
    max_mm: float

    def home(self) -> None: ...

    def move_to(self, position_mm: float) -> float:
        """Move, block until settled, and return the encoder position."""
        ...

    def position(self) -> float: ...

    def close(self) -> None: ...


@runtime_checkable
class FieldProbe(Protocol):
    """A vector magnetometer that returns a burst of samples on request."""

    def acquire(self, n: int) -> tuple[np.ndarray, float | None]:
        """Return (samples of shape (n, 3) in uT, sensor temperature in degC or None)."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class CoilDriver(Protocol):
    """Switches the coil currents between named states, e.g. "helmholtz+", "helmholtz-",
    "anti+", "anti-" (polarity relays and/or programmable supplies)."""

    states: tuple

    def set_state(self, name: str) -> None:
        """Apply the state and block until the current has settled."""
        ...

    def close(self) -> None: ...
