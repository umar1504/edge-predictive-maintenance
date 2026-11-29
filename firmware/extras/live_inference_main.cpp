#include <Arduino.h>
#include <DHT.h>
#include "model_tree.h"
#include "model_forest.h"

// ---- pins ----
const int PIN_DHT = 4;
const int PIN_TDIFF = 32;
const int PIN_WEAR = 33;
const int PIN_SPEED = 34;
const int PIN_TORQUE = 35;
const int PIN_TYPE_BTN = 13;
const int PIN_MODEL_BTN = 18;
const int PIN_LED_G = 25;
const int PIN_LED_Y = 26;
const int PIN_LED_R = 27;
const int PIN_BUZZER = 14;

enum State { NORMAL, WARNING, FAULT };
const char *STATE_NAME[] = {"NORMAL", "WARNING", "FAULT"};
const char TYPE_NAME[] = {'L', 'M', 'H'};

DHT dht(PIN_DHT, DHT22);

bool useForest = false;
int typeCode = 0;
float airC = 24.0f;
State lastState = NORMAL;
uint32_t lastDht = 0, lastSample = 0, lastPrint = 0, lastBeep = 0;
uint32_t lastTypeBtn = 0, lastModelBtn = 0;

float readRange(int pin, float lo, float hi) {
  return lo + (hi - lo) * analogRead(pin) / 4095.0f;
}

float predict(const float *x) {
  return useForest ? forest_predict_proba(x) : tree_predict_proba(x);
}

State classify(float p) {
  float fault = useForest ? FOREST_THR_FAULT : TREE_THR_FAULT;
  float warn = useForest ? FOREST_THR_WARNING : TREE_THR_WARNING;
  if (p >= fault) return FAULT;
  if (p >= warn) return WARNING;
  return NORMAL;
}

void showState(State s) {
  digitalWrite(PIN_LED_G, s == NORMAL);
  digitalWrite(PIN_LED_Y, s == WARNING);
  digitalWrite(PIN_LED_R, s == FAULT);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_TYPE_BTN, INPUT_PULLUP);
  pinMode(PIN_MODEL_BTN, INPUT_PULLUP);
  pinMode(PIN_LED_G, OUTPUT);
  pinMode(PIN_LED_Y, OUTPUT);
  pinMode(PIN_LED_R, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  analogReadResolution(12);
  dht.begin();
  Serial.println("Edge predictive maintenance: live inference");
  Serial.println("Button 1 = machine type (L/M/H), button 2 = model (tree/forest)");
}

void loop() {
  uint32_t now = millis();

  if (digitalRead(PIN_TYPE_BTN) == LOW && now - lastTypeBtn > 250) {
    typeCode = (typeCode + 1) % 3;
    lastTypeBtn = now;
  }
  if (digitalRead(PIN_MODEL_BTN) == LOW && now - lastModelBtn > 250) {
    useForest = !useForest;
    lastModelBtn = now;
    Serial.printf("Model -> %s\r\n", useForest ? "RandomForest (20 trees, depth 6)" : "Tree (depth 6)");
  }

  if (now - lastDht >= 2000) {
    float t = dht.readTemperature();
    if (!isnan(t)) airC = t;
    lastDht = now;
  }

  if (now - lastSample >= 200) {
    lastSample = now;

    // build the 9 features in the same order as FEATURES in src/features.py
    float air = airC + 273.15f;
    float tdiff = readRange(PIN_TDIFF, 7.6f, 12.1f);
    float proc = air + tdiff;
    float speed = readRange(PIN_SPEED, 1168.0f, 2886.0f);
    float torque = readRange(PIN_TORQUE, 3.8f, 76.6f);
    float wear = readRange(PIN_WEAR, 0.0f, 253.0f);
    float power = torque * speed * 2.0f * PI / 60.0f;
    float wearTorque = wear * torque;
    float x[9] = {(float)typeCode, air, proc, speed, torque, wear, tdiff, power, wearTorque};

    uint32_t t0 = micros();
    float p = predict(x);
    uint32_t dt = micros() - t0;

    State s = classify(p);
    showState(s);
    if (s == FAULT && now - lastBeep >= 1000) {
      tone(PIN_BUZZER, 1000, 150);
      lastBeep = now;
    }

    if (s != lastState || now - lastPrint >= 1000) {
      Serial.printf("[%s] type=%c air=%.1fK speed=%.0f torque=%.1f wear=%.0f tdiff=%.1f power=%.0f | P(fail)=%.3f -> %s (%lu us)\r\n",
                    useForest ? "forest" : "tree", TYPE_NAME[typeCode], air, speed, torque, wear,
                    tdiff, power, p, STATE_NAME[s], (unsigned long)dt);
      lastPrint = now;
      lastState = s;
    }
  }
}