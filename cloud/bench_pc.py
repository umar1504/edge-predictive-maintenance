import time
import statistics as st
import pandas as pd
import joblib
import requests

URL = "http://127.0.0.1:8000/predict"
TYPE = {0: "L", 1: "M", 2: "H"}

test = pd.read_csv("data/test.csv")
FEATS = [c for c in test.columns if c != "Machine failure"]
rows = test.iloc[::15].head(100)          # same rows as the ESP32 benchmark
X = rows[FEATS]


def body(name, r):
    return {"model": name, "type": TYPE[int(r["type_code"])], "air_temp": r["air_temp"],
            "process_temp": r["process_temp"], "rot_speed": r["rot_speed"],
            "torque": r["torque"], "tool_wear": r["tool_wear"]}


def show(label, ms):
    print(f"  {label}: mean={st.mean(ms):.2f} std={st.pstdev(ms):.2f} "
          f"min={min(ms):.2f} max={max(ms):.2f} ms")


for name in ["tree", "forest"]:
    m = joblib.load(f"results/final_{name}.joblib")
    m.n_jobs = 1
    print(f"\n=== {name} (n_jobs={getattr(m, 'n_jobs', None)}) ===")

    m.predict_proba(X.iloc[[0]])                       # warm-up
    ms = []
    for i in range(len(X)):
        t0 = time.perf_counter()
        m.predict_proba(X.iloc[[i]])
        ms.append((time.perf_counter() - t0) * 1000)
    show("model only, in Python      ", ms)

    requests.post(URL, json=body(name, rows.iloc[0]))   # warm-up
    ms = []
    for _, r in rows.iterrows():
        t0 = time.perf_counter()
        requests.post(URL, json=body(name, r))
        ms.append((time.perf_counter() - t0) * 1000)
    show("API, new connection each   ", ms)

    s = requests.Session()
    ms = []
    for _, r in rows.iterrows():
        t0 = time.perf_counter()
        s.post(URL, json=body(name, r))
        ms.append((time.perf_counter() - t0) * 1000)
    show("API, connection reused     ", ms)