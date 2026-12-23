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
    d = df[["DT", "RHOB:2", "GR"]].dropna().copy()
    d["depth"] = d.index
    d["well"] = f.name.split("_")[0]
    d["vp"] = 304800 / d["DT"]
    frames.append(d)
data = pd.concat(frames, ignore_index=True)

def ricker(f0=30, dt=0.001, length=0.128):
    t = np.arange(-length / 2, length / 2, dt)
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)

def synthetic(depth, vp, rho, dt=0.001):
    ai = vp * rho
    twt = 2 * np.concatenate([[0], np.cumsum(np.diff(depth) / vp[:-1])])
    tg = np.arange(0, twt[-1], dt)
    ai_t = np.interp(tg, twt, ai)
    refl = np.diff(ai_t) / (ai_t[1:] + ai_t[:-1])
    return np.convolve(refl, ricker(dt=dt), mode="same")

def corr(a, b):
    n = min(len(a), len(b))
    return float(np.corrcoef(a[:n], b[:n])[0, 1])

for w in sorted(data["well"].unique()):
    tr, te = data[data["well"] != w], data[data["well"] == w]
    depth, vp, rho_true = te["depth"].values, te["vp"].values, te["RHOB:2"].values

    rho = {}
    rho["raw Gardner"] = 0.31 * vp ** 0.25
    b, la = np.polyfit(np.log(tr["vp"]), np.log(tr["RHOB:2"]), 1)
    rho["recal Gardner"] = np.exp(la) * vp ** b
    m = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=200,
                                  max_depth=3, learning_rate=0.05, random_state=0)
    m.fit(tr[["DT", "GR"]], tr["RHOB:2"])
    rho["ML P50"] = m.predict(te[["DT", "GR"]])
    rho["constant density"] = np.full_like(vp, rho_true.mean())   # velocity only

    s_true = synthetic(depth, vp, rho_true)
    print("====", w, "| window:", round(depth[0]), "-", round(depth[-1]), "m | synthetic length:", len(s_true), "ms")
    for name, r in rho.items():
        print(f"  synthetic corr vs measured-density synthetic | {name:17s}: {corr(s_true, synthetic(depth, vp, r)):.4f}")
    print()