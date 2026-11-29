#include <Arduino.h>
#if defined(USE_TREE)
#include "model_tree.h"
#elif defined(USE_FOREST)
#include "model_forest.h"
#endif

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
}

void loop() {
  float x[9];
  for (int i = 0; i < 9; i++) x[i] = analogRead(32 + (i % 4)) * 0.1f;  // input the compiler can't predict
#if defined(USE_TREE)
  float p = tree_predict_proba(x);
#elif defined(USE_FOREST)
  float p = forest_predict_proba(x);
#else
  float p = x[0] / 1000.0f;
#endif
  Serial.printf("%.3f\r\n", p);
  delay(500);
}