"""Log magnetometer + thermocouple lines from the Arduino to JSON.

Fixed version of the original ``arduino_measure.ipynb``:
- ``time`` was used but never imported.
- The regex used ``\\d+`` so any negative field component (e.g. ``x-1``) was rejected as
  "unexpected data format" - the saved notebook output shows this happening.
- ``data_type = 'T' if 't' in data else 'M'`` was always 'T' (the key always exists),
  so the magnetometer branch could never run; every line now carries both T and B.
- Values were stored as strings; they are now numbers.
- The serial port was never closed and an interrupted run lost unsaved data.
Also accepts the JSON lines printed by the fixed imu.ino.
"""
import json
import re
import sys
import time

import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM4"
NUM = r"[-+]?\d+(?:\.\d+)?"
PATTERN = re.compile(rf"T(?P<t>{NUM})x(?P<x>{NUM})y(?P<y>{NUM})z(?P<z>{NUM})")
SAVE_INTERVAL_S = 10


def parse_line(line):
    """Return a dict with temperature (degC) and field (uT), or None."""
    line = line.strip()
    match = PATTERN.fullmatch(line)
    if match:
        return {k: float(v) for k, v in match.groupdict().items()}
    if line.startswith("{"):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return None
        if {"X", "Y", "Z"} <= d.keys():
            return {"t": d.get("T"), "x": d["X"], "y": d["Y"], "z": d["Z"], "i": d.get("i")}
    return None


def save(records):
    with open("magnetometer_data.json", "w") as f:
        json.dump(records, f, indent=2)


def main():
    records = []
    last_save = time.time()
    with serial.Serial(PORT, 9600, timeout=2) as ser:
        try:
            while True:
                raw = ser.readline().decode("utf-8", errors="replace")
                rec = parse_line(raw)
                if rec is None:
                    if raw.strip():
                        print(f"Skipped: {raw.strip()}")
                    continue
                rec["host_time"] = time.time()
                records.append(rec)
                print(rec)
                if time.time() - last_save >= SAVE_INTERVAL_S:
                    save(records)
                    last_save = time.time()
        except KeyboardInterrupt:
            pass
        finally:
            save(records)
            print(f"Saved {len(records)} records to magnetometer_data.json")


if __name__ == "__main__":
    main()
