#include <Wire.h>
#include <Adafruit_BNO08x.h>
#include <math.h>

// Changes from the version you sent are marked NEW or CHANGED.

// ============================================================
// SETTINGS
// ============================================================

#define SDA_PIN D4
#define SCL_PIN D5
#define ESC_PIN D0

#define BNO08X_RESET -1

Adafruit_BNO08x bno08x(BNO08X_RESET);
sh2_SensorValue_t sensorValue;

// Variables for the PID enable
volatile bool runPID = false;
bool pidWasRunning = false;

unsigned long lastPitchTime = 0;
uint32_t neutralDuty = 0;

// output pin servo
const int outputPin = D1;

// ACC variables
float ax = 0.0;
float ay = 0.0;
float az = 0.0;

// OMEGA variables
float pitch_rate = 0.0;
float pitch_accel = 0.0;
float previous_pitch_rate = 0.0;
unsigned long previous_gyro_time = 0;

// GYRO variables
float roll = 0.0;
float pitch = 0.0;
float yaw = 0.0;


// PID Tuning Parameters for small car
double Kp = 3.75;
double Ki = 3.75;
double Kd = 0.5;


// ESC parameters
const int PWM_MIN = 1000;
const int PWM_NEUTRAL = 1500;
const int PWM_MAX = 2000;
const int PWM_FREQUENCY = 50;
const int PWM_RESOLUTION = 14;

// Working Variables
double Setpoint = -62.0;
double Input, Output;
double error, lastError;
double errorSum, dError;
unsigned long lastTime;

const float SP_MIN = -63.0, SP_MAX = 0.0;      // allowed setpoints (deg)
const unsigned long SP_TIMEOUT_MS = 100;       // stop if MPPI goes silent
unsigned long lastSetpointTime = 0;
bool setpointStreaming = false;
char cmdBuf[32]; uint8_t cmdLen = 0;

// NEW: no-wheelie setpoints. Above this the pitch PID stays idle (output 0, integral reset),
// so it does not wind up against the ground when the setpoint is ~0 and the truck rests at ~-1 deg.
const float SP_GROUND = -2.0;

// NEW: board orientation. Set true if the BNO08x faces down: with the truck level, the
// telemetry pitch then reads about +-180 deg (asin() hid this; atan2() does not).
const bool IMU_UPSIDE_DOWN = true;    // confirmed: level truck read 179 deg

// NEW: flip protection
const float FLIP_DEG = -70.0;     // cut the PID past this nose-up angle
const float REARM_DEG = 20.0;     // re-arm once |pitch| is back below this
bool flipLatched = false;

int appliedPwm = PWM_NEUTRAL;

void setReports() {
  if (!bno08x.enableReport(SH2_ROTATION_VECTOR, 10000)) {
    Serial.println("Failed to enable rotation vector");
  }

  // // Accelerations without gravity
  if (!bno08x.enableReport(SH2_LINEAR_ACCELERATION, 10000)) {
    Serial.println("Failed to enable accelerometer");
  }

  if (!bno08x.enableReport(SH2_GYROSCOPE_CALIBRATED, 20000)) {
    Serial.println("Failed to enable gyroscope");
  }

}


void stopPID() {
  runPID = false;
  pidWasRunning = false;
  errorSum = 0.0;
  setpointStreaming = false;
  appliedPwm = PWM_NEUTRAL;
  ledcWrite(ESC_PIN, neutralDuty);
}


void handleLine(const char *line) {
  if (strcmp(line, "S") == 0 && !runPID && !flipLatched) {      // CHANGED: no start while flipped
    runPID = true;
    pidWasRunning = false;
    errorSum = 0.0;
    setpointStreaming = false;                                   // FIX: an R typed before S must not arm the timeout
    lastPitchTime = lastTime = lastSetpointTime = millis();
  }
  else if (strcmp(line, "X") == 0) {
    stopPID();
  }
  else if (line[0] == 'R' && line[1] == ',') {
    char *end;
    float sp = strtof(line + 2, &end);
    if (end != line + 2 && isfinite(sp)) {
      Setpoint = constrain(sp, SP_MIN, SP_MAX);
      lastSetpointTime = millis();
      if (runPID) setpointStreaming = true;                      // FIX: only setpoints received while running arm the timeout
    }
  }
}


void checkSerialCommands() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (cmdLen > 0) {
        cmdBuf[cmdLen] = '\0';
        handleLine(cmdBuf); cmdLen = 0;
      }
    }
    else if (cmdLen < sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = c;
    }
    else {
      cmdLen = 0;                                // line too long: drop it
    }
  }
}


// ============================================================
// SETUP
// ============================================================

void setup() {
  Serial.begin(115200);

  // PWM SETUP D0
  ledcAttach(ESC_PIN, PWM_FREQUENCY, PWM_RESOLUTION);
  neutralDuty = PWM_NEUTRAL * (1UL << PWM_RESOLUTION) * (PWM_FREQUENCY / 1000000.0f);
  ledcWrite(ESC_PIN, neutralDuty);

  // PWM SETUP D1
  ledcAttach(outputPin, PWM_FREQUENCY, PWM_RESOLUTION);
  ledcWrite(outputPin, neutralDuty);

  delay(2000);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  Serial.println("Adafruit BNO08x - ESP32-S3 I2C");

  if (!bno08x.begin_I2C(0x4A, &Wire)) {
    Serial.println("Could not find BNO08x!");
    while (1) {
      delay(100);
    }
  }

  Serial.println("BNO08x found!");
  setReports();

  Serial.println("Waiting for START command");

  lastTime = millis();
}


// ============================================================
// LOOP
// ============================================================

void loop() {


  checkSerialCommands();

  // safety if the imu does not send pitch data
  if (runPID && millis() - lastPitchTime > 150) {
    stopPID();                                                   // CHANGED: also clears setpointStreaming
  }

  // NEW: safety if MPPI stops sending setpoints (only once it has started streaming)
  if (runPID && setpointStreaming && millis() - lastSetpointTime > SP_TIMEOUT_MS) {
    stopPID();
  }

  if (!runPID) {
    ledcWrite(ESC_PIN, neutralDuty);
    errorSum = 0.0;
    pidWasRunning = false;
    appliedPwm = PWM_NEUTRAL;
  }

  // Serial.println("ESP32 LOOP RUNNING");
  if (bno08x.wasReset()) {
    setReports();
  }

  if (!bno08x.getSensorEvent(&sensorValue)) {
    return;
  }

  if (sensorValue.sensorId == SH2_LINEAR_ACCELERATION) {
      ax = sensorValue.un.linearAcceleration.x;
      ay = sensorValue.un.linearAcceleration.y;
      az = sensorValue.un.linearAcceleration.z;
  }

  if (sensorValue.sensorId == SH2_GYROSCOPE_CALIBRATED) {
    float q = sensorValue.un.gyroscope.y;
    float r = sensorValue.un.gyroscope.z;
    if (IMU_UPSIDE_DOWN) { q = -q; r = -r; }                     // NEW: IMU frame -> truck frame

    unsigned long now = micros();
    float dt = (now - previous_gyro_time) * 1e-6f;

    // CHANGED: past vertical the Euler roll jumps to +-180 deg, which flipped the sign of the
    // pitch rate (and of the D term). Map that jump back so the rate keeps its sign.
    float rl = (fabsf(roll) > HALF_PI) ? roll - copysignf(PI, roll) : roll;
    pitch_rate = q * cosf(rl) - r * sinf(rl);

    if (previous_gyro_time != 0 && dt > 0.0f && dt < 0.1f) {
      float raw_accel = (pitch_rate - previous_pitch_rate) / dt;
      pitch_accel = 0.2f * raw_accel + 0.8f * pitch_accel;
    }

    previous_pitch_rate = pitch_rate;
    previous_gyro_time = now;

  }

  if (sensorValue.sensorId == SH2_ROTATION_VECTOR) {
    float w = sensorValue.un.rotationVector.real;
    float x = sensorValue.un.rotationVector.i;
    float y = sensorValue.un.rotationVector.j;
    float z = sensorValue.un.rotationVector.k;
    if (IMU_UPSIDE_DOWN) {                                       // NEW: rotate 180 deg about x into the truck frame
      float w0 = w, x0 = x, y0 = y, z0 = z;
      w = x0; x = -w0; y = -z0; z = y0;
    }

    roll = atan2(2.0 * (w*x + y*z), 1.0 - 2.0 * (x*x + y*y));
    // CHANGED: full-range pitch in [-180, 180] deg. Identical to asin() below 90 deg;
    // past vertical it keeps going (-95, -120, ...) instead of folding back (-85, -60, ...).
    pitch = atan2(2.0 * (w*y - z*x), 1.0 - 2.0 * (x*x + y*y));
    yaw = atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z));

    lastPitchTime = millis();

  }

  if (sensorValue.sensorId != SH2_ROTATION_VECTOR) return;

  Input = pitch * RAD_TO_DEG;

  // NEW: flip protection. Past FLIP_DEG nose-up, or beyond 90 deg either way, stop and latch.
  // Re-arms only when the truck is back near level, so 'S' is ignored while it is over.
  if (Input < FLIP_DEG || fabs(Input) > 90.0) {
    if (runPID) stopPID();
    flipLatched = true;
  } else if (flipLatched && fabs(Input) < REARM_DEG) {
    flipLatched = false;
  }

  // ============================================================
  // PID CONTROLLER
  // ============================================================

  if (runPID) {
    unsigned long now = millis();
    error = Input - Setpoint;

    if (!pidWasRunning) {
      lastError = error;
      lastTime = now;
      pidWasRunning = true;
    } else {
      double dt = (double)(now - lastTime) / 1000.0;

      if (dt > 0.0) {

        if (Setpoint > SP_GROUND) {                              // NEW: no wheelie requested
          errorSum = 0.0;
          Output = 0.0;
        } else {
          dError = pitch_rate * RAD_TO_DEG;
          double pd = Kp * error + Kd * dError;
          double candidate = pd + Ki * (errorSum + error * dt);
          if ((candidate < 500.0 || error < 0.0) &&
              (candidate > -500.0 || error > 0.0)) {
            errorSum += error * dt;
          }
          Output = constrain(pd + Ki * errorSum, -500.0, 500.0);   // negative output kept (point 3)
        }

        int pwm = constrain((int)(PWM_NEUTRAL + Output), PWM_MIN, PWM_MAX);
        uint32_t duty = pwm * (1UL << PWM_RESOLUTION) * (PWM_FREQUENCY / 1000000.0f);

        ledcWrite(ESC_PIN, duty);
        appliedPwm = pwm;

        lastError = error;
        lastTime = now;
      }
    }
  }

  // ============================================================
  // USB SERIAL TRANSMISSION
  // ============================================================

  char line[96];

  // CHANGED: 7th field = active setpoint (deg). The serial node must expect 7 fields.
  int length = snprintf(line, sizeof(line), "%lu, %.4f, %.5f, %.5f, %.5f, %d, %.2f\n",
                        (unsigned long)micros(), Input, pitch_rate, pitch_accel, ax, appliedPwm, Setpoint);

  if (length > 0 && length < sizeof(line)) {
    if (Serial && Serial.availableForWrite() >= length) {
      Serial.write((const uint8_t *)line, length);
    }
  }
}