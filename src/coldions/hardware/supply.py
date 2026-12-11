"""Coil-current control through a SCPI-programmable supply (serial/USB-CDC).

Each named state maps to a list of SCPI commands, e.g. for a two-channel supply whose
second channel feeds the coil through a polarity-reversing relay:

    states = {
        "helmholtz+": ["INST CH1", "CURR 1.000", "OUTP ON", "INST CH2", "VOLT 0"],
        "helmholtz-": ["INST CH1", "CURR 1.000", "OUTP ON", "INST CH2", "VOLT 5"],
    }

The command strings are deliberately left to the rig configuration so the driver works with
any supply; ``settle_s`` should cover the coil L/R time constant several times over.
"""
from __future__ import annotations

import time


class SCPICoilDriver:
    def __init__(self, port: str, states: dict[str, list[str]], *, baudrate: int = 9600,
                 settle_s: float = 0.5, off_commands: list[str] | None = None):
        import serial

        self._ser = serial.Serial(port, baudrate, timeout=2)
        self._states = dict(states)
        self.states = tuple(states)
        self.settle_s = settle_s
        self._off = off_commands or ["OUTP OFF"]
        self.current_state: str | None = None

    def _send(self, cmd: str) -> None:
        self._ser.write((cmd + "\n").encode("ascii"))
        time.sleep(0.02)

    def set_state(self, name: str) -> None:
        if name == self.current_state:
            return
        for cmd in self._states[name]:
            self._send(cmd)
        time.sleep(self.settle_s)
        self.current_state = name

    def close(self) -> None:
        try:
            for cmd in self._off:
                self._send(cmd)
        finally:
            self._ser.close()
