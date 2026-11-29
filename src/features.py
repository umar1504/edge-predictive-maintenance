import numpy as np
import pandas as pd

TYPE_MAP = {"L": 0, "M": 1, "H": 2}

FEATURES = [
    "type_code", "air_temp", "process_temp", "rot_speed", "torque", "tool_wear",
    "temp_diff", "power", "wear_torque",
]
TARGET = "Machine failure"


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["type_code"] = df["Type"].map(TYPE_MAP)
    out["air_temp"] = df["Air temperature"]
    out["process_temp"] = df["Process temperature"]
    out["rot_speed"] = df["Rotational speed"]
    out["torque"] = df["Torque"]
    out["tool_wear"] = df["Tool wear"]

    # engineered features
    out["temp_diff"] = out["process_temp"] - out["air_temp"]
    out["power"] = out["torque"] * out["rot_speed"] * 2 * np.pi / 60  # watts
    out["wear_torque"] = out["tool_wear"] * out["torque"]
    return out[FEATURES]