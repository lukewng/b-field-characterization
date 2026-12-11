// MAX6675 thermocouple readout test.
// Fix: the original file was entirely commented out, so it had no setup()/loop() and
// would not compile. Unused magnetometer code has been removed.
#include "max6675.h"

const int thermoDO = 4, thermoCS = 5, thermoCLK = 6;
MAX6675 thermocouple(thermoCLK, thermoCS, thermoDO);

void setup() {
  Serial.begin(9600);
  Serial.println("MAX6675 test");
  delay(500);  // wait for the MAX6675 to stabilise
}

void loop() {
  Serial.print("C = ");
  Serial.println(thermocouple.readCelsius());
  Serial.print("F = ");
  Serial.println(thermocouple.readFahrenheit());
  delay(1000);  // the MAX6675 needs >= 220 ms between conversions
}
