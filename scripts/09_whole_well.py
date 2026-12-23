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

LO, HI = 600, 1400
BLOCK = 330            # samples, ~50 m
NSIM = 500
rng = np.random.default_rng(0)
wells = sorted(data["well"].unique())

def fit_ml(tr):
    m = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=200,
                                  max_depth=3, learning_rate=0.05, random_state=0)
    m.fit(tr[["GR", "depth"]], tr["DT"])
    return m

def window(w):
    return data[(data["well"] == w) & (data["depth"] >= LO) & (data["depth"] <= HI)].reset_index(drop=True)

def twt_total(depth, dt_usft):
    vp = 304800 / dt_usft
    return 2000 * np.sum(np.diff(depth) / vp[:-1])      # ms

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def sim_resid(pool, n):
    out, total = [], 0
    while total < n:
        arr = pool[rng.integers(len(pool))]
        s = rng.integers(0, len(arr) - BLOCK)
        out.append(arr[s:s + BLOCK])
        total += BLOCK
    return np.concatenate(out)[:n]

rows, band_rows = [], []
for w in wells:
    tr = data[data["well"] != w]
    te = window(w)
    y, d = te["DT"].values, te["depth"].values
    flat = np.concatenate([[False], np.diff(y) == 0])
    t_true = twt_total(d, y)

    ml = fit_ml(tr).predict(te[["GR", "depth"]])
    trend = np.polyval(np.polyfit(tr["depth"], tr["DT"], 3), d)
    trw = tr[(tr["depth"] >= LO) & (tr["depth"] <= HI)]
    const = np.full_like(y, trw["DT"].mean())

    for name, p in [("constant DT", const), ("depth trend", trend), ("ML P50", ml)]:
        rows.append({"well": w, "method": name,
                     "rmse_noflat": rmse(p[~flat], y[~flat]),
                     "time_err_ms": twt_total(d, p) - t_true})

    # calibration residuals: nested leave-one-out on the other 3 wells
    pool = []
    for c in wells:
        if c == w:
            continue
        tr2 = data[(data["well"] != w) & (data["well"] != c)]
        ce = window(c)
        pool.append(ce["DT"].values - fit_ml(tr2).predict(ce[["GR", "depth"]]))

    t_ml = twt_total(d, ml)
    sims = np.array([twt_total(d, ml + sim_resid(pool, len(y))) - t_ml for _ in range(NSIM)])
    lo, hi = np.percentile(sims, [10, 90])
    actual = t_true - t_ml
    band_rows.append({"well": w, "actual_ms": actual, "P10_ms": lo, "P90_ms": hi,
                      "inside": bool(lo <= actual <= hi), "width_ms": hi - lo})

res = pd.DataFrame(rows)
print(res.round(2).to_string(index=False))
res["abs_time_err_ms"] = res["time_err_ms"].abs()
print("\nmean over 4 held-out wells:")
print(res.groupby("method")[["rmse_noflat", "abs_time_err_ms"]].mean().round(2))
print("\ntiming-uncertainty band for ML (true minus predicted time, window ~740 ms):")
print(pd.DataFrame(band_rows).round(2).to_string(index=False))