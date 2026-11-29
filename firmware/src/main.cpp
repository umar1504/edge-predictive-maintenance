// Live inference on the device. Decisions are made locally; each result is also
// posted to the cloud API so the dashboard can show it. If WiFi or the server is
// unavailable, the device keeps deciding and alerting on its own.
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>
#include "model_tree.h"
#include "model_forest.h"

const char *URL = "http://host.wokwi.internal:8000/ingest";
const int PIN_DHT = 4, PIN_TDIFF = 32, PIN_WEAR = 33, PIN_SPEED = 34, PIN_TORQUE = 35;
const int PIN_TYPE_BTN = 13, PIN_MODEL_BTN = 18;
const int PIN_LED_G = 25, PIN_LED_Y = 26, PIN_LED_R = 27, PIN_BUZZER = 14;

enum State { NORMAL, WARNING, FAULT };
const char *STATE_NAME[] = {"NORMAL", "WARNING", "FAULT"};
const char TYPE_NAME[] = {'L', 'M', 'H'};

DHT dht(PIN_DHT, DHT22);
bool useForest = false;
int typeCode = 0;
float airC = 24.0f;
State lastState = NORMAL;
uint32_t lastDht = 0, lastSample = 0, lastPost = 0, lastBeep = 0, lastTypeBtn = 0, lastModelBtn = 0;

float readRange(int pin, float lo, float hi) { return lo + (hi - lo) * analogRead(pin) / 4095.0f; }

float predict(const float *x) { return useForest ? forest_predict_proba(x) : tree_predict_proba(x); }

State classify(float p) {
  float fault = useForest ? FOREST_THR_FAULT : TREE_THR_FAULT;
  float warn = useForest ? FOREST_THR_WARNING : TREE_THR_WARNING;
  return p >= fault ? FAULT : p >= warn ? WARNING : NORMAL;
}

void postEvent(State s, float p, uint32_t us, const float *x) {
  if (WiFi.status() != WL_CONNECTED) return;  // offline: the edge decision already happened
  char body[260];
  int len = snprintf(body, sizeof(body),
    "{\"algo\":\"%s\",\"state\":\"%s\",\"p\":%.4f,\"latency_us\":%lu,\"type\":\"%c\",\"air\":%.1f,"
    "\"speed\":%.0f,\"torque\":%.1f,\"wear\":%.0f,\"tdiff\":%.2f,\"power\":%.0f}",
    useForest ? "forest" : "tree", STATE_NAME[s], p, (unsigned long)us, TYPE_NAME[typeCode],
    x[1], x[3], x[4], x[5], x[6], x[7]);
  HTTPClient http;
  http.setConnectTimeout(800);
  http.setTimeout(800);
  http.begin(URL);
  http.addHeader("Content-Type", "application/json");
  http.POST((uint8_t *)body, len);
  http.end();
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_TYPE_BTN, INPUT_PULLUP);
  pinMode(PIN_MODEL_BTN, INPUT_PULLUP);
  pinMode(PIN_LED_G, OUTPUT); pinMode(PIN_LED_Y, OUTPUT);
  pinMode(PIN_LED_R, OUTPUT); pinMode(PIN_BUZZER, OUTPUT);
  analogReadResolution(12);
  dht.begin();
  WiFi.begin("Wokwi-GUEST", "", 6);  // not awaited: the device works without it
  Serial.println("Edge predictive maintenance: live inference + dashboard feed");
}

void loop() {
  uint32_t now = millis();

  if (digitalRead(PIN_TYPE_BTN) == LOW && now - lastTypeBtn > 250) { typeCode = (typeCode + 1) % 3; lastTypeBtn = now; }
  if (digitalRead(PIN_MODEL_BTN) == LOW && now - lastModelBtn > 250) { useForest = !useForest; lastModelBtn = now; }
  if (now - lastDht >= 2000) { float t = dht.readTemperature(); if (!isnan(t)) airC = t; lastDht = now; }

  if (now - lastSample < 200) return;
  lastSample = now;

  float air = airC + 273.15f;
  float tdiff = readRange(PIN_TDIFF, 7.6f, 12.1f);
  float speed = readRange(PIN_SPEED, 1168.0f, 2886.0f);
  float torque = readRange(PIN_TORQUE, 3.8f, 76.6f);
  float wear = readRange(PIN_WEAR, 0.0f, 253.0f);
  // same order as FEATURES in src/features.py
  float x[9] = {(float)typeCode, air, air + tdiff, speed, torque, wear, tdiff,
                torque * speed * 2.0f * (float)PI / 60.0f, wear * torque};

  uint32_t t0 = micros();
  float p = predict(x);
  uint32_t us = micros() - t0;
  State s = classify(p);

  digitalWrite(PIN_LED_G, s == NORMAL);
  digitalWrite(PIN_LED_Y, s == WARNING);
  digitalWrite(PIN_LED_R, s == FAULT);
  if (s == FAULT && now - lastBeep >= 1000) { tone(PIN_BUZZER, 1000, 150); lastBeep = now; }

  if (s != lastState || now - lastPost >= 1000) {  // report on change, and once a second
    Serial.printf("[%s] P(fail)=%.3f -> %s (%lu us)\r\n", useForest ? "forest" : "tree", p, STATE_NAME[s], (unsigned long)us);
    postEvent(s, p, us, x);
    lastPost = millis();
    lastState = s;
  }
}