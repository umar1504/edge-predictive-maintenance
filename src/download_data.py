from ucimlrepo import fetch_ucirepo
import pandas as pd

ds = fetch_ucirepo(id=601)  # AI4I 2020 Predictive Maintenance Dataset
df = pd.concat([ds.data.features, ds.data.targets], axis=1)

# keep the ID columns too if the loader provides them
if ds.data.ids is not None and len(ds.data.ids.columns) > 0:
    df = pd.concat([ds.data.ids, df], axis=1)

df.to_csv("data/ai4i2020.csv", index=False)
print(df.shape)
print(df.columns.tolist())