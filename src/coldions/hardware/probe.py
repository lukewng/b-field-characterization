"""Serial driver for the ``firmware/field_probe`` Arduino sketch."""
from __future__ import annotations

import logging
import time

import numpy as np

from ..protocol import AcquisitionFooter, ProbeSample, parse_line

log = logging.getLogger(__name__)


class ProbeError(RuntimeError):
    pass


class SerialFieldProbe:
    """AK09918 magnetometer + MAX6675 thermocouple behind a command/response protocol.

    ``acquire(n)`` sends ``ACQ n`` and collects exactly ``n`` consecutive 100 Hz samples,
    so each burst is tied to one stage position (the original logger streamed at 1 Hz with
    no link to where the actuator was).
    """

    def __init__(self, port: str, baudrate: int = 115200, timeout_s: float = 2.0):
        import serial  # imported lazily so the analysis code works without pyserial

        self._ser = serial.Serial(port, baudrate, timeout=timeout_s)
        time.sleep(2.0)  # most Arduinos reset when the port opens
        self._ser.reset_input_buffer()
        ident = self.query("ID?")
        if not isinstance(ident, dict) or ident.get("id") != "coldions-field-probe":
            raise ProbeError(f"unexpected device identity: {ident!r}")
        self.firmware = ident.get("fw")
        self.lsb_ut = float(ident.get("lsb_uT", 0.15))

    def _readline(self) -> str:
        raw = self._ser.readline()
        if not raw:
            raise ProbeError("serial read timed out")
        return raw.decode("ascii", errors="replace")

    def query(self, command: str):
        self._ser.write((command + "\n").encode("ascii"))
        for _ in range(20):
            parsed = parse_line(self._readline(), self.__dict__.get("lsb_ut", 0.15))
            if parsed is not None:
                return parsed
        raise ProbeError(f"no reply to {command!r}")

    def acquire(self, n: int):
        if not 1 <= n <= 10000:
            raise ValueError("n must be in 1..10000")
        self._ser.write(f"ACQ {n}\n".encode("ascii"))
        samples: list[ProbeSample] = []
        while True:
            item = parse_line(self._readline(), self.lsb_ut)
            if isinstance(item, ProbeSample):
                if item.overflow:
                    raise ProbeError("magnetometer overflow (|B| > 4.9 mT)")
                samples.append(item)
            elif isinstance(item, AcquisitionFooter):
                if item.n != len(samples):
                    raise ProbeError(f"expected {item.n} samples, received {len(samples)}")
                if item.data_overruns:
                    log.warning("%d data-overrun events during acquisition", item.data_overruns)
                arr = np.array([[s.bx, s.by, s.bz] for s in samples])
                return arr, item.temp_c
            elif isinstance(item, dict) and "error" in item:
                raise ProbeError(item["error"])

    def close(self) -> None:
        self._ser.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
