#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>
#include "model_tree.h"

const char *URL = "http://host.wokwi.internal:8000/predict";
const int PIN_DHT = 4, PIN_TDIFF = 32, PIN_WEAR = 33, PIN_SPEED = 34, PIN_TORQUE = 35;
const int PIN_LED_G = 25, PIN_LED_Y = 26, PIN_LED_R = 27, PIN_BUZZER = 14;

DHT dht(PIN_DHT, DHT22);
float airC = 24.0f;
uint32_t n = 0, edgeAlerts = 0, cloudOk = 0, cloudFail = 0;

float readRange(int pin, float lo, float hi) {
  return lo + (hi - lo) * analogRead(pin) / 4095.0f;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_G, OUTPUT); pinMode(PIN_LED_Y, OUTPUT);
  pinMode(PIN_LED_R, OUTPUT); pinMode(PIN_BUZZER, OUTPUT);
  analogReadResolution(12);
  dht.begin();
  WiFi.begin("Wokwi-GUEST", "", 6);
  while (WiFi.status() != WL_CONNECTED) delay(100);
  Serial.println("Offline test: edge decides locally, cloud is tried every 3 s (machine type fixed to L)");
}

void loop() {
  static uint32_t last = 0;
  if (millis() - last < 3000) return;
  last = millis();
  n++;

  float t = dht.readTemperature();
  if (!isnan(t)) airC = t;
  float air = airC + 273.15f;
  float tdiff = readRange(PIN_TDIFF, 7.6f, 12.1f);
  float proc = air + tdiff;
  float speed = readRange(PIN_SPEED, 1168.0f, 2886.0f);
  float torque = readRange(PIN_TORQUE, 3.8f, 76.6f);
  float wear = readRange(PIN_WEAR, 0.0f, 253.0f);
  float x[9] = {0.0f, air, proc, speed, torque, wear, tdiff,
                torque * speed * 2.0f * PI / 60.0f, wear * torque};

  // ---- edge: always available ----
  uint32_t t0 = micros();
  float p = tree_predict_proba(x);
  uint32_t us = micros() - t0;
  int s = p >= TREE_THR_FAULT ? 2 : p >= TREE_THR_WARNING ? 1 : 0;
  digitalWrite(PIN_LED_G, s == 0);
  digitalWrite(PIN_LED_Y, s == 1);
  digitalWrite(PIN_LED_R, s == 2);
  if (s == 2) { tone(PIN_BUZZER, 1000, 200); edgeAlerts++; }

  // ---- cloud: needs the server ----
  char body[200];
  int len = snprintf(body, sizeof(body),
    "{\"model\":\"tree\",\"type\":\"L\",\"air_temp\":%.1f,\"process_temp\":%.1f,"
    "\"rot_speed\":%.0f,\"torque\":%.1f,\"tool_wear\":%.0f}", x[1], x[2], x[3], x[4], x[5]);
  HTTPClient http;
  http.setConnectTimeout(1500);
  http.setTimeout(1500);
  http.begin(URL);
  http.addHeader("Content-Type", "application/json");
  uint32_t c0 = millis();
  int code = http.POST((uint8_t *)body, len);
  String resp = (code > 0) ? http.getString() : String("");
  uint32_t ms = millis() - c0;
  http.end();

  const char *names[] = {"NORMAL", "WARNING", "FAULT"};
  char cloud[80];
  if (code == 200) { cloudOk++; snprintf(cloud, sizeof(cloud), "OK in %lu ms", (unsigned long)ms); }
  else { cloudFail++; snprintf(cloud, sizeof(cloud), "FAILED (code %d) after %lu ms", code, (unsigned long)ms); }

  Serial.printf("[#%lu] edge: %s P=%.3f (%lu us) | cloud: %s | totals: edge alerts=%lu, cloud ok=%lu, cloud failed=%lu\r\n",
                (unsigned long)n, names[s], p, (unsigned long)us, cloud,
                (unsigned long)edgeAlerts, (unsigned long)cloudOk, (unsigned long)cloudFail);
}