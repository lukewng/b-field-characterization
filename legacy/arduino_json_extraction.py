"""Read N JSON magnetometer lines from the Arduino and save them.

Usage: python arduino_json_extraction.py PORT [N]
Fixes: the port was hard-coded to one Mac's device name, N was hard-coded to 3 (while the
comment said 10), and the port was not closed if decoding raised an error.
"""
import json
import sys

import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM4"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
data_list = []

with serial.Serial(port, 9600, timeout=5) as ser:
    try:
        while len(data_list) < n:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if not line.startswith("{"):
                continue  # e.g. "Waiting Sensor"
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            data_list.append(data)
            print(data)
    except KeyboardInterrupt:
        pass

with open("magnetometer_data.json", "w") as json_file:
    json.dump(data_list, json_file, indent=4)
