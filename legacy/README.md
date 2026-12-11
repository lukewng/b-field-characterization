# Original lab code (bug-fixed)

This folder holds the code my lab partner ([@puriishaan](https://github.com/puriishaan)) wrote during
our NUS Centre for Quantum Technologies quantization-axis field-mapping project
([original repository](https://github.com/puriishaan/Thorlabs-Actuator-Magnometer-Code)).
The first commit in this repository imports it unchanged; the second commit fixes the bugs below.
The rewritten, extended version lives in [`../src/coldions`](../src/coldions).

| File | What it does | Fixes |
|---|---|---|
| `thorlab_control.py` (was `.ipynb`) | Homes the KDC101 and steps the actuator in fixed increments | `CC_GetRealValueFromDeviceUnit` converted the output buffer instead of the position; homing and moves were not waited for (1 s sleep); a step of 0 looped forever (visible in the saved notebook output); float accumulation could skip the last point; the device was not closed on errors; dead `main()` call inside the function; wrong stage named in the comment |
| `kinesis_helpers.py` (was `changed_v.txt`) | Started refactor into helper functions | Would not parse (mixed tabs/spaces), used undefined `b`/`c`, `get_pos` had the same conversion bug |
| `arduino_measure.py` (was `.ipynb`) | Logs `T..x..y..z..` serial lines to JSON | `time` not imported; regex rejected negative field components; T/M branch always chose T; values stored as strings; port never closed |
| `arduino_json_extraction.py` | Saves N JSON lines from the Arduino | Hard-coded port and count; port not closed on error |
| `imu.ino` | AK09918 magnetometer readout | Integer conversion truncated readings to 1 uT (sensor resolution is 0.15 uT); errors and overflow ignored; stopped after 3 readings; now also reports temperature |
| `temp_sensor.ino` | MAX6675 thermocouple test | Entire file was commented out, so it did not compile |

`AK09918.*`, `ICM20600.h`, `MPU6050*`, `I2Cdev.*` and `helper_3dmath.h` are the vendor sensor
libraries (Seeed Studio / Jeff Rowberg, MIT licence) and are unchanged.
