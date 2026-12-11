"""coldions - automated mapping of ion-trap quantization-axis magnetic fields.

A motorised Thorlabs actuator scans a 3-axis magnetometer along the quantization axis;
the measured field map is calibrated, drift-corrected and fitted to a Biot-Savart model of
the coil system so that experiment and simulation can be compared quantitatively.
"""
from .physics import Coil, CoilSystem, coil_pair, helmholtz_center_field

__version__ = "0.2.0"
__all__ = ["Coil", "CoilSystem", "coil_pair", "helmholtz_center_field", "__version__"]
