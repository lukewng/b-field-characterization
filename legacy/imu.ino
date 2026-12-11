// Read the AK09918 magnetometer (Grove IMU 9DOF) and the MAX6675 thermocouple,
// printing one JSON line per reading.
//
// Fixes relative to the original:
//  - ak09918.getData() converts with integer maths (raw * 15 / 100), truncating every
//    reading to whole microtesla and throwing away the sensor's 0.15 uT resolution.
//    We read raw counts and convert with floating point.
//  - initialize() errors and magnetic overflow (HOFL) were ignored.
//  - Serial.begin() was called twice; max6675.h was included but not used.
//  - Readings stopped forever after n = 3; set N_READINGS = 0 to stream continuously.

#include <Wire.h>
#include "AK09918.h"
#include "max6675.h"

const float UT_PER_LSB = 0.15f;
const long N_READINGS = 0;           // 0 = stream forever
const unsigned long PERIOD_MS = 1000;

const int thermoDO = 4, thermoCS = 5, thermoCLK = 6;
MAX6675 thermocouple(thermoCLK, thermoCS, thermoDO);
AK09918 ak09918;
long i = 0;

void setup() {
  Serial.begin(9600);
  Wire.begin();
  delay(500);  // MAX6675 needs time to stabilise

  AK09918_err_type_t err = ak09918.initialize();
  if (err != AK09918_ERR_OK) {
    Serial.print("{\"error\": \"");
    Serial.print(ak09918.strError(err));
    Serial.println("\"}");
  }
  ak09918.switchMode(AK09918_POWER_DOWN);
  ak09918.switchMode(AK09918_CONTINUOUS_100HZ);
  while (ak09918.isDataReady() != AK09918_ERR_OK) {
    Serial.println("Waiting Sensor");
    delay(1000);
  }
}

void loop() {
  if (N_READINGS > 0 && i >= N_READINGS) {
    delay(1000);
    return;
  }
  if (ak09918.isDataReady() == AK09918_ERR_OK) {
    int32_t x, y, z;
    AK09918_err_type_t err = ak09918.getRawData(&x, &y, &z);
    if (err == AK09918_ERR_OK || err == AK09918_ERR_OVERFLOW) {
      Serial.print("{\"i\": ");   Serial.print(i);
      Serial.print(", \"X\": ");  Serial.print(x * UT_PER_LSB, 2);
      Serial.print(", \"Y\": ");  Serial.print(y * UT_PER_LSB, 2);
      Serial.print(", \"Z\": ");  Serial.print(z * UT_PER_LSB, 2);
      Serial.print(", \"T\": ");  Serial.print(thermocouple.readCelsius(), 2);
      Serial.print(", \"overflow\": "); Serial.print(err == AK09918_ERR_OVERFLOW ? "true" : "false");
      Serial.println("}");
      i++;
    }
  }
  delay(PERIOD_MS);
}
