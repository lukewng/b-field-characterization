"""Step a Thorlabs Z8-series actuator (KDC101 K-Cube) through a 1D position scan.

Fixed version of the original ``thorlab_control.ipynb``.  See README.md for the list of fixes.
Windows only: needs the Thorlabs Kinesis software installed.
"""
import os
import sys
import time
from ctypes import CDLL, byref, c_char_p, c_double, c_int, c_short, c_uint, cdll

KINESIS_DIR = r"C:\Program Files\Thorlabs\Kinesis"
SERIAL_NUM = c_char_p(b"27005881")
# Z8-series DC servo actuator (e.g. Z825B): 512 encoder counts/rev x 67.49:1 gearbox / 1 mm pitch.
# (The original comment said PRM1-Z8, which is a rotation stage in degrees.)
STEPS_PER_REV = 512.0 * 67.49
GEARBOX_RATIO = 1.0
PITCH_MM = 1.0
TRAVEL_MM = 25.0
MOVING_BITS = 0x00000010 | 0x00000020 | 0x00000200  # moving CW | moving CCW | homing
HOMED_BIT = 0x00000400


def load_library() -> CDLL:
    if sys.version_info < (3, 8):
        os.chdir(KINESIS_DIR)
    else:
        os.add_dll_directory(KINESIS_DIR)
    lib = cdll.LoadLibrary("Thorlabs.MotionControl.KCube.DCServo.dll")
    lib.CC_GetStatusBits.restype = c_uint
    lib.CC_GetPosition.restype = c_int
    lib.CC_Open.restype = c_short
    return lib


def wait_until_stopped(lib, serial_num, timeout_s=60.0, poll_s=0.05):
    """Block until the controller reports that it is not moving or homing."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        lib.CC_RequestStatusBits(serial_num)
        time.sleep(poll_s)
        if not (lib.CC_GetStatusBits(serial_num) & MOVING_BITS):
            return
    raise TimeoutError("Actuator did not stop moving within %.0f s" % timeout_s)


def to_device_units(lib, serial_num, mm):
    dev = c_int()
    lib.CC_GetDeviceUnitFromRealValue(serial_num, c_double(mm), byref(dev), 0)
    return dev.value


def get_position_mm(lib, serial_num):
    lib.CC_RequestPosition(serial_num)
    time.sleep(0.2)
    dev_pos = lib.CC_GetPosition(serial_num)
    real_pos = c_double()
    # Bug fix: the original passed real_pos (the output buffer) instead of dev_pos here.
    lib.CC_GetRealValueFromDeviceUnit(serial_num, c_int(dev_pos), byref(real_pos), 0)
    return real_pos.value


def move_to(lib, serial_num, a_mm):
    """Translate the probe by ``a_mm`` from the start position (device position 25 - a mm)."""
    target_mm = TRAVEL_MM - a_mm
    target_dev = to_device_units(lib, serial_num, target_mm)
    lib.CC_SetMoveAbsolutePosition(serial_num, c_int(target_dev))
    lib.CC_MoveAbsolute(serial_num)
    wait_until_stopped(lib, serial_num)
    print(f"Translation {a_mm:.3f} mm -> device position {target_mm:.3f} mm ({target_dev} counts)")


def scan_positions(final_mm, step_mm):
    """Index-based positions, so float round-off cannot drop the last point."""
    if not 0 < final_mm <= TRAVEL_MM:
        raise ValueError(f"final translation must be in (0, {TRAVEL_MM}] mm")
    if step_mm <= 0:
        raise ValueError("step must be positive (a step of 0 loops forever)")
    n = int(round(final_mm / step_mm))
    return [min(i * step_mm, final_mm) for i in range(n + 1)]


def main():
    final_mm = float(input("Final translation b in mm (0 < b <= 25): "))
    step_mm = float(input("Step c in mm (> 0): "))
    dwell_s = float(input("Dwell time at each point in s: "))
    positions = scan_positions(final_mm, step_mm)

    lib = load_library()
    if lib.TLI_BuildDeviceList() != 0:
        raise RuntimeError("Kinesis could not build the device list")
    if lib.CC_Open(SERIAL_NUM) != 0:
        raise RuntimeError("Could not open KDC101 %s" % SERIAL_NUM.value.decode())
    try:
        lib.CC_StartPolling(SERIAL_NUM, c_int(200))
        time.sleep(0.5)
        lib.CC_SetMotorParamsExt(SERIAL_NUM, c_double(STEPS_PER_REV), c_double(GEARBOX_RATIO), c_double(PITCH_MM))
        lib.CC_Home(SERIAL_NUM)
        wait_until_stopped(lib, SERIAL_NUM, timeout_s=120)  # original slept 1 s while homing takes ~10-60 s
        print(f"Position after homing: {get_position_mm(lib, SERIAL_NUM):.4f} mm")

        for a in positions:
            move_to(lib, SERIAL_NUM, a)
            time.sleep(dwell_s)  # measurement window, now separate from travel time
        move_to(lib, SERIAL_NUM, 0.0)
    finally:
        lib.CC_StopPolling(SERIAL_NUM)
        lib.CC_Close(SERIAL_NUM)


if __name__ == "__main__":
    main()
