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

LO, HI, L, EDGE = 600, 1400, 300, 20        # window, gap length (m), edge samples
GAP_STARTS = [650, 850, 1050]

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def gap_ms(depth, dt_usft):
    vp = 304800 / dt_usft
    return 2000 * np.sum(np.diff(depth) / vp[:-1])

rows = []
for w in sorted(data["well"].unique()):
    tr = data[data["well"] != w]
    te = data[(data["well"] == w) & (data["depth"] >= LO) & (data["depth"] <= HI)].reset_index(drop=True)

    m = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=200,
                                  max_depth=3, learning_rate=0.05, random_state=0)
    m.fit(tr[["GR", "depth"]], tr["DT"])
    te["ml"] = m.predict(te[["GR", "depth"]])

    for g0 in GAP_STARTS:
        g1 = g0 + L
        gap = te[(te["depth"] >= g0) & (te["depth"] < g1)]
        before = te[te["depth"] < g0].tail(EDGE)
        after = te[te["depth"] >= g1].head(EDGE)
        if len(gap) < 10 or len(before) < EDGE or len(after) < EDGE:
            continue
        d, y = gap["depth"].values, gap["DT"].values

        # 1) linear interpolation of the well's own DT across the gap
        lin = np.interp(d, [before["depth"].iloc[-1], after["depth"].iloc[0]],
                           [before["DT"].mean(), after["DT"].mean()])
        # 2) ML P50
        ml = gap["ml"].values
        # 3) ML anchored: shift ML by edge residuals, linearly across the gap
        r_lo = (before["DT"] - before["ml"]).mean()
        r_hi = (after["DT"] - after["ml"]).mean()
        resid = np.interp(d, [before["depth"].iloc[-1], after["depth"].iloc[0]], [r_lo, r_hi])
        mla = ml + resid

        t_true = gap_ms(d, y)
        for name, p in [("linear interp", lin), ("ML P50", ml), ("ML anchored", mla)]:
            rows.append({"well": w, "gap": f"{g0}-{g1}", "method": name,
                         "rmse": rmse(p, y), "time_err_ms": gap_ms(d, p) - t_true})

res = pd.DataFrame(rows)
res["abs_time_err_ms"] = res["time_err_ms"].abs()
print(res.round(2).to_string(index=False))
print("\nmean over all well/gap cases:")
print(res.groupby("method")[["rmse", "abs_time_err_ms"]].mean().round(2))
print("\nworst case per method:")
print(res.groupby("method")[["rmse", "abs_time_err_ms"]].max().round(2))