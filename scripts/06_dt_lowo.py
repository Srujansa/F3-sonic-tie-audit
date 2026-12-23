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
print(data.groupby("well")["depth"].agg(["min", "max", "count"]), "\n")

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def twt_ms(depth, dt_usft):
    vp = 304800 / dt_usft
    dz = np.diff(depth)
    return 2000 * np.cumsum(dz / vp[:-1])          # ms, relative to top of interval

for w in sorted(data["well"].unique()):
    tr, te = data[data["well"] != w], data[data["well"] == w]
    y = te["DT"].values
    print("==== held-out:", w, "| interval:", round(te["depth"].min()), "-", round(te["depth"].max()), "m")

    # (a) depth-trend baseline: DT = polynomial(depth), fitted on training wells
    coef = np.polyfit(tr["depth"], tr["DT"], 3)
    pred_a = np.polyval(coef, te["depth"])

    # (b) quantile gradient boosting on GR + depth
    q = {}
    for alpha in (0.1, 0.5, 0.9):
        m = GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=200,
                                      max_depth=3, learning_rate=0.05, random_state=0)
        m.fit(tr[["GR", "depth"]], tr["DT"])
        q[alpha] = m.predict(te[["GR", "depth"]])
    cover = float(np.mean((y >= q[0.1]) & (y <= q[0.9])))

    t_true = twt_ms(te["depth"].values, y)
    for name, pred in [("depth trend", pred_a), ("ML P50", q[0.5]),
                       ("ML P10", q[0.1]), ("ML P90", q[0.9])]:
        t_pred = twt_ms(te["depth"].values, pred)
        print(f"  {name:12s} RMSE: {rmse(pred, y):6.2f} us/ft | bias: {np.mean(pred - y):6.2f}"
              f" | TWT drift at base: {t_pred[-1] - t_true[-1]:7.2f} ms (true interval {t_true[-1]:.0f} ms)")
    print(f"  ML P10-P90 coverage: {cover:.3f} (ideal 0.80)\n")