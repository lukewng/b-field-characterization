"""Reusable helpers for the KDC101 actuator.

Fixed version of the original ``changed_v.txt`` (broken indentation, mixed tabs/spaces,
undefined variables ``b`` and ``c``, and ``get_pos`` converting the wrong value).
The helpers now share the implementation in thorlab_control.py.
"""
import time

from thorlab_control import (SERIAL_NUM, GEARBOX_RATIO, PITCH_MM, STEPS_PER_REV, get_position_mm,
                             load_library, move_to, scan_positions, wait_until_stopped)
from ctypes import c_double, c_int

lib = load_library()


def open_device(serial_num=SERIAL_NUM):
    if lib.TLI_BuildDeviceList() != 0 or lib.CC_Open(serial_num) != 0:
        raise RuntimeError("Could not open the KDC101")
    lib.CC_StartPolling(serial_num, c_int(200))
    lib.CC_SetMotorParamsExt(serial_num, c_double(STEPS_PER_REV), c_double(GEARBOX_RATIO), c_double(PITCH_MM))


def close_device(serial_num=SERIAL_NUM):
    lib.CC_StopPolling(serial_num)
    lib.CC_Close(serial_num)


def home(serial_num=SERIAL_NUM):
    lib.CC_Home(serial_num)
    wait_until_stopped(lib, serial_num, timeout_s=120)


def get_pos(serial_num=SERIAL_NUM):
    return get_position_mm(lib, serial_num)


def move(final_dest, step_size, pause_duration, serial_num=SERIAL_NUM):
    for a in scan_positions(final_dest, step_size):
        move_to(lib, serial_num, a)
        time.sleep(pause_duration)
