import pandas as pd
import joblib
import requests

URL = "http://127.0.0.1:8000/predict"
test = pd.read_csv("data/test.csv").head(200)
TYPE = {0: "L", 1: "M", 2: "H"}

models = {"tree": joblib.load("results/final_tree.joblib"),
          "forest": joblib.load("results/final_forest.joblib")}
FEATS = [c for c in test.columns if c != "Machine failure"]

for name, m in models.items():
    ref = m.predict_proba(test[FEATS])[:, 1]
    worst = 0.0
    for i, row in test.iterrows():
        body = {"model": name, "type": TYPE[int(row["type_code"])],
                "air_temp": row["air_temp"], "process_temp": row["process_temp"],
                "rot_speed": row["rot_speed"], "torque": row["torque"],
                "tool_wear": row["tool_wear"]}
        p = requests.post(URL, json=body, timeout=5).json()["probability"]
        worst = max(worst, abs(p - ref[i]))
    print(f"{name}: max |API - direct| over {len(test)} rows = {worst:.2e}")