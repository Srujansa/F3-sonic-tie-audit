import lasio
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor

base = Path(__file__).resolve().parent.parent
wells_dir = base / "wells"

# ---- build one table of measured-interval samples from all wells ----
frames = []
for f in sorted(wells_dir.glob("*.las")):
    df = lasio.read(f).df()
    d = df[["DT", "RHOB:2", "GR"]].dropna().copy()
    d["depth"] = d.index
    d["well"] = f.name.split("_")[0]
    frames.append(d)
data = pd.concat(frames, ignore_index=True)
data["vp"] = 304800 / data["DT"]          # us/ft -> m/s
print(data.groupby("well").size(), "\n")

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

feature_sets = {"DT+GR": ["DT", "GR"], "DT+GR+depth": ["DT", "GR", "depth"]}

for test_well in sorted(data["well"].unique()):
    train = data[data["well"] != test_well]
    test = data[data["well"] == test_well]
    y = test["RHOB:2"].values
    print("==== held-out well:", test_well, "| test samples:", len(test))

    # (a) raw Gardner
    pred_a = 0.31 * test["vp"] ** 0.25
    print("  raw Gardner          RMSE:", round(rmse(pred_a, y), 4),
          "| bias:", round(float(np.mean(pred_a - y)), 4))

    # (b) Gardner recalibrated on the 3 training wells: rho = a * vp^b
    b, loga = np.polyfit(np.log(train["vp"]), np.log(train["RHOB:2"]), 1)
    pred_b = np.exp(loga) * test["vp"] ** b
    print("  recalibrated Gardner RMSE:", round(rmse(pred_b, y), 4),
          "| bias:", round(float(np.mean(pred_b - y)), 4))

    # (c) quantile gradient boosting: P10, P50, P90
    for name, feats in feature_sets.items():
        q = {}
        for alpha in (0.1, 0.5, 0.9):
            m = GradientBoostingRegressor(loss="quantile", alpha=alpha,
                                          n_estimators=200, max_depth=3,
                                          learning_rate=0.05, random_state=0)
            m.fit(train[feats], train["RHOB:2"])
            q[alpha] = m.predict(test[feats])
        cover = float(np.mean((y >= q[0.1]) & (y <= q[0.9])))
        print(f"  ML [{name}]  RMSE(P50):", round(rmse(q[0.5], y), 4),
              "| bias:", round(float(np.mean(q[0.5] - y)), 4),
              "| P10-P90 coverage:", round(cover, 3), "(ideal 0.80)")
    print()