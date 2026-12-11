"""Thorlabs KDC101 K-Cube DC servo controller via the Kinesis C API (Windows).

Compared with the original lab script this driver declares ctypes signatures, waits on the
controller status bits rather than fixed sleeps, approaches every target from one direction
to remove lead-screw backlash, enforces soft travel limits and always releases the device.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from ctypes import POINTER, byref, c_char_p, c_double, c_int, c_short, c_uint, cdll

from ..constants import KDC_STATUS_HOMED, KDC_STATUS_MOVING, Z8_COUNTS_PER_MM, Z825_TRAVEL_MM

log = logging.getLogger(__name__)
DEFAULT_KINESIS_DIR = r"C:\Program Files\Thorlabs\Kinesis"


class KinesisError(RuntimeError):
    pass


class KDC101Stage:
    """Z8-series actuator on a KDC101.  Positions are in mm.

    Parameters
    ----------
    serial_number : controller serial number, e.g. "27005881".
    backlash_mm : every move finishes in the +direction after first going to
        ``target - backlash_mm`` when approaching from above (0 disables).
    min_mm, max_mm : soft travel limits.
    simulate : use the Kinesis built-in simulator (requires Kinesis Simulator running).
    """

    def __init__(self, serial_number: str, *, counts_per_mm: float = Z8_COUNTS_PER_MM,
                 backlash_mm: float = 0.05, min_mm: float = 0.0, max_mm: float = Z825_TRAVEL_MM,
                 poll_ms: int = 100, move_timeout_s: float = 60.0, kinesis_dir: str = DEFAULT_KINESIS_DIR,
                 simulate: bool = False):
        if sys.platform != "win32":
            raise KinesisError("The Kinesis C API is only available on Windows; use SimulatedStage instead.")
        self.serial = c_char_p(serial_number.encode())
        self.counts_per_mm = counts_per_mm
        self.backlash_mm = backlash_mm
        self.min_mm, self.max_mm = min_mm, max_mm
        self.move_timeout_s = move_timeout_s
        self._simulate = simulate
        self._lib = self._load(kinesis_dir)
        if simulate:
            self._lib.TLI_InitializeSimulations()
        if self._lib.TLI_BuildDeviceList() != 0:
            raise KinesisError("TLI_BuildDeviceList failed")
        err = self._lib.CC_Open(self.serial)
        if err != 0:
            raise KinesisError(f"CC_Open({serial_number}) returned error {err}")
        self._lib.CC_StartPolling(self.serial, c_int(poll_ms))
        time.sleep(3 * poll_ms / 1000)
        self._lib.CC_SetMotorParamsExt(self.serial, c_double(counts_per_mm), c_double(1.0), c_double(1.0))

    @staticmethod
    def _load(kinesis_dir):
        os.add_dll_directory(kinesis_dir)
        lib = cdll.LoadLibrary("Thorlabs.MotionControl.KCube.DCServo.dll")
        lib.TLI_BuildDeviceList.restype = c_short
        lib.CC_Open.argtypes = [c_char_p]
        lib.CC_Open.restype = c_short
        lib.CC_StartPolling.argtypes = [c_char_p, c_int]
        lib.CC_GetStatusBits.argtypes = [c_char_p]
        lib.CC_GetStatusBits.restype = c_uint
        lib.CC_GetPosition.argtypes = [c_char_p]
        lib.CC_GetPosition.restype = c_int
        lib.CC_SetMoveAbsolutePosition.argtypes = [c_char_p, c_int]
        lib.CC_MoveAbsolute.argtypes = [c_char_p]
        lib.CC_Home.argtypes = [c_char_p]
        lib.CC_SetMotorParamsExt.argtypes = [c_char_p, c_double, c_double, c_double]
        lib.CC_GetDeviceUnitFromRealValue.argtypes = [c_char_p, c_double, POINTER(c_int), c_int]
        lib.CC_GetRealValueFromDeviceUnit.argtypes = [c_char_p, c_int, POINTER(c_double), c_int]
        return lib

    # -- unit conversion -------------------------------------------------------------------
    def _to_counts(self, mm: float) -> int:
        out = c_int()
        self._lib.CC_GetDeviceUnitFromRealValue(self.serial, c_double(mm), byref(out), 0)
        return out.value

    def _to_mm(self, counts: int) -> float:
        out = c_double()
        self._lib.CC_GetRealValueFromDeviceUnit(self.serial, c_int(counts), byref(out), 0)
        return out.value

    # -- motion ----------------------------------------------------------------------------
    def status(self) -> int:
        self._lib.CC_RequestStatusBits(self.serial)
        return int(self._lib.CC_GetStatusBits(self.serial))

    def _wait(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        time.sleep(0.05)
        while self.status() & KDC_STATUS_MOVING:
            if time.monotonic() > deadline:
                raise KinesisError(f"move did not finish within {timeout_s:.0f} s")
            time.sleep(0.02)

    def home(self) -> None:
        self._lib.CC_Home(self.serial)
        self._wait(timeout_s=180.0)
        if not self.status() & KDC_STATUS_HOMED:
            raise KinesisError("homing did not complete")
        log.info("homed at %.4f mm", self.position())

    def _move_raw(self, mm: float) -> None:
        self._lib.CC_SetMoveAbsolutePosition(self.serial, c_int(self._to_counts(mm)))
        self._lib.CC_MoveAbsolute(self.serial)
        self._wait(self.move_timeout_s)

    def move_to(self, position_mm: float) -> float:
        if not self.min_mm <= position_mm <= self.max_mm:
            raise ValueError(f"{position_mm} mm outside soft limits [{self.min_mm}, {self.max_mm}]")
        current = self.position()
        if self.backlash_mm > 0 and position_mm < current:
            self._move_raw(max(self.min_mm, position_mm - self.backlash_mm))
        self._move_raw(position_mm)
        return self.position()

    def position(self) -> float:
        self._lib.CC_RequestPosition(self.serial)
        time.sleep(0.02)
        return self._to_mm(self._lib.CC_GetPosition(self.serial))

    def close(self) -> None:
        try:
            self._lib.CC_StopPolling(self.serial)
            self._lib.CC_Close(self.serial)
        finally:
            if self._simulate:
                self._lib.TLI_UninitializeSimulations()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
