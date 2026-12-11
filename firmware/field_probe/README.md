# field_probe firmware

Arduino sketch for the AK09918 magnetometer (Seeed Grove IMU 9DOF) plus a MAX6675 thermocouple.
Install the **MAX6675 library** (Adafruit) from the Arduino Library Manager; the Seeed `AK09918` and
`I2Cdev` sources (MIT licence) are included here.  Protocol: see the header of `field_probe.ino`.

At 115200 baud each sample line is about 45 bytes, so the link sustains the sensor's 100 Hz rate.
