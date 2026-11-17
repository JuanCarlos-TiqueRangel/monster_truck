
#include <Wire.h>
#include <Adafruit_BNO08x.h>
#include <math.h>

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
// double Kp = 3.8;
// double Ki = 2.0;
// double Kd = 0.5;

// double Kp = 3.5;
// double Ki = 2.0;
// double Kd = 0.5;

// PID Tuning
double Kp = 3.7;
double Ki = 3.7;
double Kd = 0.5;

// double Kp = 5.5;
// double Kd = 0.5;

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


void checkSerialCommands() {
  while (Serial.available() > 0) {
    char command = Serial.read();

    if (command == 'S' && !runPID) {
      lastPitchTime = millis();
      runPID = true;
      pidWasRunning = false;
      errorSum = 0.0;
      lastTime = millis();
    }

    if (command == 'X') {
      runPID = false;
      pidWasRunning = false;
      errorSum = 0.0;
      appliedPwm = PWM_NEUTRAL;
      ledcWrite(ESC_PIN, neutralDuty);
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
    runPID = false;
    pidWasRunning = false;
    appliedPwm = PWM_NEUTRAL;
    ledcWrite(ESC_PIN, neutralDuty);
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

    unsigned long now = micros();
    float dt = (now - previous_gyro_time) * 1e-6f;

    pitch_rate = q * cosf(roll) - r * sinf(roll);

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

    roll = atan2(2.0 * (w*x + y*z), 1.0 - 2.0 * (x*x + y*y));
    pitch = asin(constrain(2.0 * (w*y - z*x), -1.0, 1.0));
    yaw = atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z));

    lastPitchTime = millis();

  }
  if (sensorValue.sensorId != SH2_ROTATION_VECTOR) return;

  Input = pitch * RAD_TO_DEG;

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
        
        // errorSum += error * dt;
        // dError = (error - lastError) / dt;
        // double pd = Kp * error + Kd * dError;
        // double candidate = pd + Ki * (errorSum + error * dt);
        // if ((candidate < 500.0 || error < 0.0) &&
        //     (candidate > -500.0 || error > 0.0)) {
        //   errorSum += error * dt;
        // }
        // Output = constrain(pd + Ki * errorSum, -500.0, 500.0);


      if (dt > 0.0) {
        // errorSum += error * dt;
        // dError = pitch_rate * RAD_TO_DEG;
        // Output = Kp * error + Ki * errorSum + Kd * dError;
        // Output = Kp * error + Kd * dError;
        // Output = constrain(Output, -500.0, 500.0);
        //errorSum += error * dt;
        
        dError = (error - lastError) / dt;
        double pd = Kp * error + Kd * dError;
        double candidate = pd + Ki * (errorSum + error * dt);
        if ((candidate < 500.0 || error < 0.0) &&
            (candidate > -500.0 || error > 0.0)) {
          errorSum += error * dt;
        }
        Output = constrain(pd + Ki * errorSum, -500.0, 500.0);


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

  int length = snprintf(line, sizeof(line), "%lu, %.4f, %.5f, %.5f, %.5f, %d\n",
                        (unsigned long)micros(), Input, pitch_rate, pitch_accel, ax, appliedPwm);

  if (length > 0 && length < sizeof(line)) {
    if (Serial && Serial.availableForWrite() >= length) {
      Serial.write((const uint8_t *)line, length);
    }
  }
}
