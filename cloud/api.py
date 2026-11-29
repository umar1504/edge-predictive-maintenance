import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from features import make_features  # same formulas as training

MODELS = {
    "tree": joblib.load(ROOT / "results" / "final_tree.joblib"),
    "forest": joblib.load(ROOT / "results" / "final_forest.joblib"),
}
MODELS["forest"].n_jobs = 1
THRESHOLDS = {
    "tree": {"fault": 0.385, "warning": 0.058},
    "forest": {"fault": 0.299, "warning": 0.042},
}

app = FastAPI(title="Predictive maintenance: cloud baseline")


class Reading(BaseModel):
    model: str = "tree"          # "tree" or "forest"
    type: str                    # "L", "M" or "H"
    air_temp: float              # K
    process_temp: float          # K
    rot_speed: float             # rpm
    torque: float                # Nm
    tool_wear: float             # min


@app.post("/predict")
def predict(r: Reading):
    raw = pd.DataFrame([{
        "Type": r.type,
        "Air temperature": r.air_temp,
        "Process temperature": r.process_temp,
        "Rotational speed": r.rot_speed,
        "Torque": r.torque,
        "Tool wear": r.tool_wear,
    }])
    p = float(MODELS[r.model].predict_proba(make_features(raw))[0, 1])
    t = THRESHOLDS[r.model]
    state = "FAULT" if p >= t["fault"] else "WARNING" if p >= t["warning"] else "NORMAL"
    return {"probability": p, "state": state}


@app.get("/health")
def health():
    return {"status": "ok"}

# ---- paste at the bottom of cloud/api.py (after the /health route) ----
from collections import deque
from datetime import datetime

EVENTS = deque(maxlen=1000)


class Event(BaseModel):
    algo: str          # "tree" or "forest"
    state: str         # NORMAL / WARNING / FAULT, decided on the device
    p: float           # P(failure)
    latency_us: int    # on-device inference time
    type: str
    air: float
    speed: float
    torque: float
    wear: float
    tdiff: float
    power: float


@app.post("/ingest")
def ingest(e: Event):
    d = e.model_dump()
    d["ts"] = datetime.now().isoformat(timespec="seconds")
    EVENTS.append(d)
    return {"stored": len(EVENTS)}


@app.get("/events")
def events(limit: int = 300):
    return list(EVENTS)[-limit:]


@app.delete("/events")
def clear_events():
    EVENTS.clear()
    return {"stored": 0}