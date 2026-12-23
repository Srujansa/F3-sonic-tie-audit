import lasio
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor

base = Path(__file__).resolve().parent.parent
wells_dir = base / "wells"

frames = []
for f in sorted(wells_dir.glob("*.las")):
    df = lasio.read(f).df()
    d = df[["DT", "GR"]].dropna().copy()
    d["depth"] = d.index
    d["well"] = f.name.split("_")[0]
    frames.append(d)
data = pd.concat(frames, ignore_index=True)

LO, HI = 600, 1400          # window shared by all 4 wells

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def twt_ms(depth, dt_usft):
    vp = 304800 / dt_usft
    return 2000 * np.cumsum(np.diff(depth) / vp[:-1])

rows = []
for w in sorted(data["well"].unique()):
    tr = data[data["well"] != w]
    te = data[(data["well"] == w) & (data["depth"] >= LO) & (data["depth"] <= HI)]
    y = te["DT"].values
    flat = np.concatenate([[False], np.diff(y) == 0])      # filled samples

    coef = np.polyfit(tr["depth"], tr["DT"], 3)
    preds = {"depth trend": np.polyval(coef, te["depth"])}

    m = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=200,
                                  max_depth=3, learning_rate=0.05, random_state=0)
    m.fit(tr[["GR", "depth"]], tr["DT"])
    preds["ML P50"] = m.predict(te[["GR", "depth"]])

    t_true = twt_ms(te["depth"].values, y)
    for name, p in preds.items():
        t_pred = twt_ms(te["depth"].values, p)
        rows.append({
            "well": w, "method": name,
            "rmse_noflat": rmse(p[~flat], y[~flat]),
            "bias": float(np.mean(p - y)),
            "drift_ms": t_pred[-1] - t_true[-1],
            "window_ms": t_true[-1],
        })

res = pd.DataFrame(rows)
res["drift_pct"] = 100 * res["drift_ms"] / res["window_ms"]
print(res.round(2).to_string(index=False))

res["abs_drift_ms"] = res["drift_ms"].abs()
print("\nmean over 4 wells:")
print(res.groupby("method")[["rmse_noflat", "abs_drift_ms"]].mean().round(2))