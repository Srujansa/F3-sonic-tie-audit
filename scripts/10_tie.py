"""Step 10: preliminary seismic-well tie for the 4 F3 wells.

Put these 8 files in  F3_Project/tie_data/ :
  F02-1_5x5.sgy  F03-2_5x5.sgy  F03-4_5x5.sgy  F06-1_5x5.sgy   (OpendTect SEG-Y exports)
  f201 (= F02-1 time-depth)  f03-2  f03-4  f06-1                (OpendTect time-depth exports)

Needs: pip install segyio scipy
Constant-density synthetic (density barely changed the synthetic in Step 5).
"""
import os
import numpy as np
import pandas as pd
import segyio
from pathlib import Path
from scipy.ndimage import uniform_filter1d

DATA = Path(os.environ.get("TIE_DATA", Path(__file__).resolve().parent.parent / "tie_data"))
WELLS = {"F02-1": "f201", "F03-2": "f03-2", "F03-4": "f03-4", "F06-1": "f06-1"}
MD_LO, MD_HI = 600, 1400          # same window as the sonic experiments
CENTRE = 12                        # middle trace of the 5x5 block

def ricker(f0, dt=0.001, length=0.14):
    t = np.arange(-length / 2, length / 2 + dt, dt)
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)

def load_td(name):
    td = pd.read_csv(DATA / name, sep="\t")
    td.columns = ["MD", "TVD", "TVDSS", "TWT", "Vint"]
    td = td[td["TWT"].cummax() == td["TWT"]]        # drop rows where time goes backwards
    td = td[td["TWT"].diff().fillna(1) > 0]
    return td.reset_index(drop=True)

def velocity_in_time(td, t0, t1):
    t = np.arange(t0, t1, 1.0)                       # 1 ms grid (TWT)
    z = np.interp(t, td["TWT"].values, td["TVDSS"].values)
    v = 2 * np.gradient(z, t / 1000.0)               # interval velocity, m/s
    return t, v

def synthetic(v, f0=40):
    v = uniform_filter1d(v, 5)
    r = np.zeros_like(v)
    r[1:] = np.diff(v) / (v[1:] + v[:-1])            # reflectivity, constant density
    return np.convolve(r, ricker(f0), mode="same")

def lag_scan(syn, t, seis_t, seis, maxlag=40):
    s = np.interp(t, seis_t, seis)
    sl = slice(maxlag, len(t) - maxlag)
    return [(L, np.corrcoef(np.roll(syn, L)[sl], s[sl])[0, 1]) for L in range(-maxlag, maxlag + 1)]

rows = []
for well, td_file in WELLS.items():
    td = load_td(td_file)
    with segyio.open(DATA / f"{well}_5x5.sgy", ignore_geometry=True) as sgy:
        seis = sgy.trace.raw[CENTRE].astype(float)
        seis_t = sgy.samples
    t0 = np.interp(MD_LO, td["MD"], td["TWT"])
    t1 = np.interp(MD_HI, td["MD"], td["TWT"])
    t, v = velocity_in_time(td, t0 - 40, min(t1 + 40, td["TWT"].max() - 2))
    for f0 in (30, 40, 50):
        scan = lag_scan(synthetic(v, f0), t, seis_t, seis)
        c0 = dict(scan)[0]
        lag, cbest = max(scan, key=lambda x: abs(x[1]))
        rows.append({"well": well, "wavelet_Hz": f0, "window_ms": f"{t0:.0f}-{t1:.0f}",
                     "corr_lag0": round(c0, 3), "best_corr": round(cbest, 3), "best_lag_ms": lag})

res = pd.DataFrame(rows)
print(res.to_string(index=False))
print("\nNegative corr at lag 0 in several wells = seismic polarity is opposite to the "
      "synthetic's. Judge the tie on |corr|, and fix polarity once, for all wells.")
