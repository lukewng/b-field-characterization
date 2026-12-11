// coldions field probe firmware (Arduino Uno/Nano/Mega)
//
// AK09918 3-axis magnetometer (Grove IMU 9DOF, I2C) + MAX6675 thermocouple (bit-banged SPI).
// Command/response protocol at 115200 baud, newline-terminated:
//
//   ID?        -> {"id":"coldions-field-probe","fw":"1.0.0","lsb_uT":0.15}
//   ACQ <n>    -> n x {"k":i,"t_us":micros,"raw":[x,y,z],"ovf":0|1}
//                 then {"done":n,"temp_c":T,"dor":overruns}
//   TEMP?      -> {"temp_c":T}
//   SELFTEST   -> {"selftest":"ok"} or {"error":"..."}
//
// Samples are consecutive 100 Hz conversions sent as raw counts; the host converts to uT,
// so no resolution is lost to integer arithmetic on the microcontroller.

#include <Wire.h>
#include "AK09918.h"
#include "max6675.h"

static const char *FW_VERSION = "1.0.0";
static const int THERMO_DO = 4, THERMO_CS = 5, THERMO_CLK = 6;
static const unsigned long TEMP_MIN_INTERVAL_MS = 250;  // MAX6675 conversion time is 220 ms
static const unsigned long SAMPLE_TIMEOUT_MS = 100;

AK09918 mag;
MAX6675 thermocouple(THERMO_CLK, THERMO_CS, THERMO_DO);
char line[32];
uint8_t lineLen = 0;
unsigned long lastTempMs = 0;
float lastTempC = NAN;

float readTemperature() {
  unsigned long now = millis();
  if (isnan(lastTempC) || now - lastTempMs >= TEMP_MIN_INTERVAL_MS) {
    lastTempC = thermocouple.readCelsius();
    lastTempMs = now;
  }
  return lastTempC;
}

void printError(const char *msg) {
  Serial.print(F("{\"error\":\""));
  Serial.print(msg);
  Serial.println(F("\"}"));
}

void startContinuous() {
  mag.switchMode(AK09918_POWER_DOWN);
  delay(1);
  mag.switchMode(AK09918_CONTINUOUS_100HZ);
}

void acquire(long n) {
  if (n < 1 || n > 10000) {
    printError("n out of range");
    return;
  }
  long overruns = 0;
  // Discard any conversion that completed before the command arrived.
  int32_t x, y, z;
  if (mag.isDataReady() == AK09918_ERR_OK) mag.getRawData(&x, &y, &z);
  for (long k = 0; k < n; k++) {
    unsigned long t0 = millis();
    while (mag.isDataReady() != AK09918_ERR_OK) {
      if (millis() - t0 > SAMPLE_TIMEOUT_MS) {
        printError("magnetometer timeout");
        return;
      }
    }
    if (mag.isDataSkip() == AK09918_ERR_DOR) overruns++;
    unsigned long t = micros();
    AK09918_err_type_t err = mag.getRawData(&x, &y, &z);
    if (err != AK09918_ERR_OK && err != AK09918_ERR_OVERFLOW) {
      printError("magnetometer read failed");
      return;
    }
    Serial.print(F("{\"k\":"));   Serial.print(k);
    Serial.print(F(",\"t_us\":")); Serial.print(t);
    Serial.print(F(",\"raw\":["));  Serial.print(x);
    Serial.print(',');              Serial.print(y);
    Serial.print(',');              Serial.print(z);
    Serial.print(F("],\"ovf\":"));  Serial.print(err == AK09918_ERR_OVERFLOW ? 1 : 0);
    Serial.println('}');
  }
  Serial.print(F("{\"done\":")); Serial.print(n);
  Serial.print(F(",\"temp_c\":")); Serial.print(readTemperature(), 2);
  Serial.print(F(",\"dor\":"));    Serial.print(overruns);
  Serial.println('}');
}

void handle(char *cmd) {
  if (strcmp(cmd, "ID?") == 0) {
    Serial.print(F("{\"id\":\"coldions-field-probe\",\"fw\":\""));
    Serial.print(FW_VERSION);
    Serial.println(F("\",\"lsb_uT\":0.15}"));
  } else if (strncmp(cmd, "ACQ ", 4) == 0) {
    acquire(atol(cmd + 4));
  } else if (strcmp(cmd, "TEMP?") == 0) {
    Serial.print(F("{\"temp_c\":")); Serial.print(readTemperature(), 2); Serial.println('}');
  } else if (strcmp(cmd, "SELFTEST") == 0) {
    AK09918_err_type_t err = mag.selfTest();
    startContinuous();
    if (err == AK09918_ERR_OK) Serial.println(F("{\"selftest\":\"ok\"}"));
    else printError("self-test failed");
  } else {
    printError("unknown command");
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);
  delay(500);  // MAX6675 power-up
  if (mag.initialize() != AK09918_ERR_OK) printError("AK09918 init failed");
  startContinuous();
  readTemperature();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      line[lineLen] = '\0';
      if (lineLen) handle(line);
      lineLen = 0;
    } else if (lineLen < sizeof(line) - 1) {
      line[lineLen++] = c;
    }
  }
}
