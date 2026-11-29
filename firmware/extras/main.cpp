#include <Arduino.h>
#include "model_tree.h"
#include "model_forest.h"
#include "test_data.h"

static float outBuf[N_TEST];

static void evaluate(const char *name, float (*predict)(const float *), const float *ref,
                     float thrFault, float thrWarning) {
  // time the whole batch, then divide: micros() is too coarse for a single call
  uint32_t t0 = micros();
  for (int i = 0; i < N_TEST; i++) outBuf[i] = predict(TEST_X[i]);
  uint32_t elapsed = micros() - t0;

  double maxDiff = 0;
  uint32_t flipFault = 0, flipWarn = 0;
  uint32_t tpF = 0, fpF = 0, fnF = 0, tpW = 0, fpW = 0, fnW = 0;

  for (int i = 0; i < N_TEST; i++) {
    double d = fabs((double)outBuf[i] - (double)ref[i]);
    if (d > maxDiff) maxDiff = d;

    bool fault = outBuf[i] >= thrFault, warn = outBuf[i] >= thrWarning;
    if (fault != (ref[i] >= thrFault)) flipFault++;
    if (warn != (ref[i] >= thrWarning)) flipWarn++;

    bool actual = TEST_Y[i] == 1;
    if (fault && actual) tpF++;
    if (fault && !actual) fpF++;
    if (!fault && actual) fnF++;
    if (warn && actual) tpW++;
    if (warn && !actual) fpW++;
    if (!warn && actual) fnW++;
  }

  Serial.printf("\n=== %s ===\n", name);
  Serial.printf("max |C - Python| = %.2e\n", maxDiff);
  Serial.printf("decision flips vs Python: Fault=%lu  Warning=%lu\n",
                (unsigned long)flipFault, (unsigned long)flipWarn);
  Serial.printf("Fault   state: TP=%lu FP=%lu FN=%lu\n", (unsigned long)tpF, (unsigned long)fpF, (unsigned long)fnF);
  Serial.printf("Warning state: TP=%lu FP=%lu FN=%lu\n", (unsigned long)tpW, (unsigned long)fpW, (unsigned long)fnW);
  Serial.printf("batch time = %lu us for %d rows -> %.2f us per prediction\n",
                (unsigned long)elapsed, N_TEST, (double)elapsed / N_TEST);
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("Parity test: ESP32 C code vs Python (test set)");
  Serial.printf("Free heap: %lu bytes\n", (unsigned long)ESP.getFreeHeap());

  evaluate("Tree (depth 6)", tree_predict_proba, REF_TREE, TREE_THR_FAULT, TREE_THR_WARNING);
  evaluate("RandomForest (20, d6)", forest_predict_proba, REF_FOREST, FOREST_THR_FAULT, FOREST_THR_WARNING);

  Serial.println("\nDone.");
}

void loop() {
  delay(1000);
}