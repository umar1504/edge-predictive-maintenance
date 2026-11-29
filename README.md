# Edge-Based Intelligent Predictive Maintenance for IoT-Enabled Machines

An ESP32 prototype with an edge-versus-cloud evaluation.

**Authors:** Umar Farooq (i221978) and Anas Hamid (i221951), FAST NUCES, Islamabad.
Course project (Development Track).

## Overview

Cloud-centred predictive maintenance adds network latency, depends on connectivity and
moves a lot of data. This project makes the failure decision **on the microcontroller
itself**. A decision tree and a random forest trained on the AI4I 2020 dataset are
exported as dependency-free C arrays and run on an ESP32 (simulated in Wokwi). The device
raises a three-state alert (Normal / Warning / Fault) locally, and is compared against a
FastAPI cloud service running the same models. A Streamlit dashboard monitors the device.

## System architecture

```
 Offline training (PC)             Edge device (ESP32 in Wokwi)         Cloud baseline + dashboard (PC)
 ---------------------             ----------------------------         -------------------------------
 AI4I 2020 data                    DHT22, 4 potentiometers,             FastAPI: /predict /ingest /events
   -> features, models,  model.h     2 buttons                          Streamlit live monitor
      thresholds        --------->  -> 9 features -> tree or forest
   -> export to C arrays            -> Normal / Warning / Fault   --->  decision report (POST /ingest)
                                       LEDs + buzzer
```

The device decision never depends on the server. The server only receives a report
afterwards. Raw readings are sent to `/predict` only in the edge-versus-cloud benchmark.

## Key results

Test set: 1,500 rows, 51 failures (used once, after all choices were frozen).

| Model | Alert | Threshold | Precision | Recall | TP / FP / FN | PR-AUC |
|---|---|---|---|---|---|---|
| Decision tree (depth 6) | Fault | 0.385 | 1.000 | 0.765 | 39 / 0 / 12 | 0.875 |
| Decision tree (depth 6) | Warning | 0.058 | 0.383 | 0.902 | 46 / 74 / 5 | 0.875 |
| Random forest (20 trees, depth 6) | Fault | 0.299 | 0.898 | 0.863 | 44 / 5 / 7 | 0.916 |
| Random forest (20 trees, depth 6) | Warning | 0.042 | 0.511 | 0.922 | 47 / 45 / 4 | 0.916 |

| | Tree | Forest |
|---|---|---|
| C code vs Python, decision flips (1,500 rows) | 0 | 0 |
| Edge inference per prediction (simulated) | 33 us | 647 us |
| Extra flash | 468 B | 15.8 KB |
| Extra static RAM | 0 | 0 |
| Cloud API on the PC, mean | 26.3 ms | 30.4 ms |
| Cloud end-to-end via Wokwi, mean | 193.6 ms | 190.3 ms |

- Local decisions were about 47-800x faster than the same API on the PC and about
  290-5,900x faster than the end-to-end path through the simulator.
- The edge sent no data per decision; a cloud decision sent at least 163 B.
- With the server stopped, the device still raised a Fault on all 18 cycles while the
  cloud request failed on the 4 cycles the server was down.

## Repository structure

```
data/         ai4i2020.csv, train.csv, val.csv, test.csv
notebooks/    01_eda, 02_preprocessing, 03_models, 04_imbalance,
              05_threshold, 06_final_models
src/          features.py, export_model.py, make_test_header.py, download_data.py
results/      metric tables, plots, trained models, serial-output evidence
firmware/     platformio.ini, wokwi.toml, diagram.json, include/, src/, extras/
cloud/        api.py, test_api.py, bench_pc.py
dashboard/    app.py
```

## Requirements

- Python 3.11 (developed on 3.11.9)
- VS Code with the **PlatformIO IDE** and **Wokwi Simulator** extensions
  (a free Wokwi license is needed: press F1, then "Wokwi: Request a new License")

## Reproducing the results

All Python commands are run from the project root.

**1. Set up the environment (Windows PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

**2. Data and models**

```powershell
python src/download_data.py        # only if data/ai4i2020.csv is missing
```

Then run the notebooks in `notebooks/` in order (`01` to `06`). They write the splits
(`data/train.csv`, `val.csv`, `test.csv`), the result tables and the final models
(`results/final_tree.joblib`, `results/final_forest.joblib`).

**3. Export the models to C**

```powershell
python src/export_model.py         # writes firmware/include/model_tree.h and model_forest.h
python src/make_test_header.py     # writes firmware/include/test_data.h (parity test data)
```

`export_model.py` also checks the exported arrays against scikit-learn
(expect `decision flips = {'Fault': 0, 'Warning': 0}`).

**4. Build and run the firmware**

1. In VS Code, open the `firmware/` folder itself (File > Open Folder). PlatformIO only
   recognises the project when `platformio.ini` is at the root of the opened folder.
2. Build with the checkmark in the status bar (Ctrl+Alt+B).
3. Press F1 and run **Wokwi: Start Simulator**.

In the simulator, the knobs set temperature difference, speed, torque and tool wear, the
DHT22 sets air temperature, one button cycles machine type (L/M/H) and the other switches
between the tree and the forest.

The parity-test firmware (C code vs Python on all 1,500 test rows) is kept in
`firmware/extras/parity_main.cpp`. Copy it over `firmware/src/main.cpp` to re-run it.

**5. Cloud baseline and dashboard**

Start the API first, then the dashboard:

```powershell
uvicorn cloud.api:app --host 0.0.0.0
streamlit run dashboard/app.py
```

The simulated ESP32 reaches the API through the Wokwi IoT gateway at
`host.wokwi.internal`. The API exposes `POST /predict`, `GET /health`, `POST /ingest` and
`GET /events`. The edge-versus-cloud tests are in `cloud/test_api.py` and
`cloud/bench_pc.py`. Serial-output logs for the parity, benchmark and offline tests are
stored under `results/`.

## Method summary

- **Data:** AI4I 2020 (10,000 rows, 3.39% failures). Identifier and failure-mode columns
  are excluded to avoid label leakage. Stratified 70/15/15 split, seed 42.
- **Features (9):** type code, air temperature, process temperature, rotational speed,
  torque, tool wear, plus temperature difference, power and wear x torque.
- **Models compared:** logistic regression, trees of depth 4/6/8, a 20-tree random forest
  and gradient boosting (non-edge reference), with 5-fold stratified cross-validation.
- **Imbalance:** no handling, class weights and SMOTE were compared. Neither weights nor
  SMOTE improved PR-AUC, so the final models use no resampling and tuned thresholds.
- **Thresholds:** Fault = F2-maximising threshold; Warning = highest threshold with
  recall >= 0.90, both chosen on out-of-fold training predictions.
- **Deployment:** trees are flattened to constant arrays (feature, threshold, children,
  leaf probability). Thresholds are stored as `double` to avoid comparison flips.

## Limitations

- AI4I 2020 is synthetic, so results show feasibility, not field performance.
- The test set has only 51 failures, so differences between models are within wide
  uncertainty.
- Sensing is simulated. Potentiometers stand in for speed, torque and tool wear, and the
  MPU6050 from the proposal was not used because it cannot supply torque or tool wear.
- Edge latency is Wokwi's simulated chip time, not measured on silicon. No physical
  ESP32 validation was done.
- The cloud round trip includes the simulator's network path, so it is not representative
  of a real network.
- The prototype uses unauthenticated HTTP and has no update mechanism.

## Future work

Validation on a physical ESP32 with real sensors, vibration features from an MPU6050,
time-series data and real-world datasets, single-precision thresholds or quantisation to
cut latency, calibrated probabilities, and secure over-the-air updates.

## Citation and data

Dataset: S. Matzka, "Explainable artificial intelligence for predictive maintenance
applications," 3rd Int. Conf. on Artificial Intelligence for Industries (AI4I), 2020.
UCI Machine Learning Repository, doi: 10.24432/C5HS5C.
