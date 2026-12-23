"""Step 13: the two summary figures for the README / one-page PDF.
Needs F3_Project/tie_data/ (LAS, *_5x5.sgy, time-depth tables) and writes to F3_Project/figures/.
pip install lasio segyio scipy scikit-learn matplotlib
"""
import os, warnings
import numpy as np, pandas as pd, lasio, segyio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import uniform_filter1d, median_filter
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
U = Path(os.environ.get("TIE_DATA", BASE / "tie_data"))
OUT = Path(os.environ.get("FIG_OUT", BASE / "figures")); OUT.mkdir(exist_ok=True)
W = {"F02-1": "f201", "F03-2": "f03-2", "F03-4": "f03-4", "F06-1": "f06-1"}
LO, HI, POL = 600, 1400, -1      # window (m); POL: positive-peak Ricker correlates negatively here

logs = {}
for w in W:
    d = lasio.read(U / f"{w}_logs.las").df()[["DT", "GR"]].dropna()
    d["depth"] = d.index; d["well"] = w; logs[w] = d
data = pd.concat(logs.values(), ignore_index=True)

def load_td(fn):
    td = pd.read_csv(U / fn, sep="\t"); td.columns = ["MD", "TVD", "TVDSS", "TWT", "Vint"]
    td = td[td["TWT"].cummax() == td["TWT"]]; td = td[td["TWT"].diff().fillna(1) > 0]
    return td.reset_index(drop=True)

def ricker(f0, dt=0.001, L=0.14):
    t = np.arange(-L / 2, L / 2 + dt, dt); a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)

def synth(depth, dt_usft, t0, tgrid):
    v = 304800 / dt_usft
    t = t0 + 2000 * np.concatenate([[0], np.cumsum(np.diff(depth) / v[:-1])])
    vt = uniform_filter1d(np.interp(tgrid, t, v), 5)
    r = np.zeros_like(vt); r[1:] = np.diff(vt) / (vt[1:] + vt[:-1])
    return np.convolve(r, ricker(40), mode="same"), t[-1] - t0

def fit_ml(tr):
    return GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=200, max_depth=3,
                                     learning_rate=0.05, random_state=0).fit(tr[["GR", "depth"]], tr["DT"])

tie = {m: [] for m in ("True sonic", "ML sonic (GR+depth)", "Depth trend")}
example = None
for w, fn in W.items():
    tr = data[data.well != w]
    te = logs[w][(logs[w].depth >= LO) & (logs[w].depth <= HI)].reset_index(drop=True)
    d = te.depth.values; dt_true = median_filter(te.DT.values, size=11)
    ml = fit_ml(tr).predict(te[["GR", "depth"]])
    trend = np.polyval(np.polyfit(tr.depth, tr.DT, 3), d)
    td = load_td(fn); t0 = np.interp(LO, td.MD, td.TWT); tgrid = np.arange(t0, t0 + 800, 1.0)
    with segyio.open(U / f"{w}_5x5.sgy", ignore_geometry=True) as s:
        seis = np.interp(tgrid, s.samples, s.trace.raw[12].astype(float))
    _, T = synth(d, dt_true, t0, tgrid); sl = slice(40, int(T) - 40)
    for name, dtv in (("True sonic", dt_true), ("ML sonic (GR+depth)", ml), ("Depth trend", trend)):
        syn, _ = synth(d, dtv, t0, tgrid)
        tie[name].append(POL * np.corrcoef(syn[sl], seis[sl])[0, 1])
    if w == "F03-4":
        example = (d, dt_true, ml)

# ---- Figure A: true vs ML sonic, whole trace and with the 50 m trend removed ----
d, y, p = example
k = np.ones(333) / 333
hp = lambda x: x - np.convolve(x, k, "same")
fig, ax = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
ax[0].plot(y, d, lw=1, label="true DT (LAS)"); ax[0].plot(p, d, lw=1.5, label="ML P50 (GR+depth)")
ax[0].set_title("Sonic, F03-4 (held out)"); ax[0].set_xlabel("DT (us/ft)"); ax[0].legend(fontsize=8)
ax[1].plot(hp(y)[200:-200], d[200:-200], lw=1); ax[1].plot(hp(p)[200:-200], d[200:-200], lw=1.5)
ax[1].set_title("Same, 50 m trend removed"); ax[1].set_xlabel("DT residual (us/ft)")
ax[0].invert_yaxis(); ax[0].set_ylabel("Depth (m)")
for a in ax: a.grid(alpha=0.3)
fig.suptitle("Trend recovered, reflector-scale detail not")
plt.tight_layout(); plt.savefig(OUT / "05_true_vs_ml_sonic.png", dpi=150); plt.close()

# ---- Figure B: tie correlation by well and sonic version ----
wells = list(W); x = np.arange(len(wells)); wd = 0.26
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, (name, vals) in enumerate(tie.items()):
    ax.bar(x + (i - 1) * wd, vals, wd, label=name)
ax.set_xticks(x); ax.set_xticklabels(wells); ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("Tie correlation at lag 0 (polarity-matched)")
ax.set_title("Seismic-well tie correlation by sonic version (600-1400 m)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "06_tie_correlation_by_sonic.png", dpi=150); plt.close()
print({k_: np.round(v, 3).tolist() for k_, v in tie.items()})
print("saved to", OUT)
