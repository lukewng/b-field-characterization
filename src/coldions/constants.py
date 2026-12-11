"""Instrument constants."""

# AK09918 3-axis magnetometer (AKM datasheet): 16-bit, 0.15 uT/LSB, +-4912 uT range.
AK09918_UT_PER_LSB = 0.15
AK09918_RANGE_UT = 4912.0
# Uniform quantisation noise of one LSB, in uT rms.
AK09918_QUANT_RMS_UT = AK09918_UT_PER_LSB / 12**0.5

# Thorlabs Z8-series DC servo actuators (Z806/Z812/Z825B): 512 counts/rev encoder,
# 67.49:1 gearbox, 1.0 mm lead screw -> 34554.96 encoder counts per mm.
Z8_COUNTS_PER_MM = 512 * 67.49
Z825_TRAVEL_MM = 25.0

# KDC101 status bits (Kinesis KCube DCServo API).
KDC_STATUS_FWD_LIMIT = 0x00000001
KDC_STATUS_REV_LIMIT = 0x00000002
KDC_STATUS_MOVING_CW = 0x00000010
KDC_STATUS_MOVING_CCW = 0x00000020
KDC_STATUS_HOMING = 0x00000200
KDC_STATUS_HOMED = 0x00000400
KDC_STATUS_MOVING = KDC_STATUS_MOVING_CW | KDC_STATUS_MOVING_CCW | KDC_STATUS_HOMING

# MAX6675: 0.25 degC resolution, needs >= 220 ms per conversion.
MAX6675_RESOLUTION_C = 0.25
