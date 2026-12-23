"""Step 12: what do the logs look like at the horizon (Demo 5 / FS7) at each well?

1. In OpendTect, hover each well on the horizon and read TWT (Z values), Energy and Similarity
   from the status bar. Fill the three dicts below (ms, energy value, similarity 0-1).
2. Needs F3_Project/tie_data/ with the 4 LAS files and the 4 time-depth tables (f201, f03-2, f03-4, f06-1).
   pip install lasio scipy
"""
import os
import numpy as np, pandas as pd, lasio
from pathlib import Path
from scipy.ndimage import median_filter, uniform_filter1d

TWT    = {"F02-1": 941.062, "F03-2": 643.9861, "F03-4": 593.3751, "F06-1": 940.1478}
ENERGY = {"F02-1": 978.688, "F03-2": 2193.96,  "F03-4": 788.75,   "F06-1": 351.924}
SIM    = {"F02-1": 0.8698,  "F03-2": 0.6723,   "F03-4": 0.7712,   "F06-1": 0.6340}
HALF = 20   # ms either side of the horizon to inspect

DATA = Path(os.environ.get("TIE_DATA", Path(__file__).resolve().parent.parent / "tie_data"))
TD = {"F02-1": "f201", "F03-2": "f03-2", "F03-4": "f03-4", "F06-1": "f06-1"}

def load_td(fn):
    td = pd.read_csv(DATA / fn, sep="\t"); td.columns = ["MD", "TVD", "TVDSS", "TWT", "Vint"]
    td = td[td["TWT"].cummax() == td["TWT"]]; td = td[td["TWT"].diff().fillna(1) > 0]
    return td.reset_index(drop=True)

rows = []
for w, fn in TD.items():
    if TWT[w] is None:
        print(f"{w}: TWT not filled in, skipped"); continue
    td = load_td(fn)
    las = lasio.read(DATA / f"{w}_logs.las").df()
    log = las[["DT", "GR"]].dropna()
    md0 = np.interp(TWT[w], td["TWT"], td["MD"])
    md_lo = np.interp(TWT[w] - HALF, td["TWT"], td["MD"])
    md_hi = np.interp(TWT[w] + HALF, td["TWT"], td["MD"])
    seg = log[(log.index >= md_lo) & (log.index <= md_hi)]
    if len(seg) < 20:
        print(f"{w}: no sonic/GR at {md0:.0f} m MD (TWT {TWT[w]} ms is outside the logged interval)"); continue
    v = 304800 / median_filter(seg["DT"].values, size=11)
    v = uniform_filter1d(v, 5)
    r = np.diff(v) / (v[1:] + v[:-1])
    rows.append({"well": w, "TWT_ms": TWT[w], "MD_m": round(md0, 1),
                 "DT_mean": round(seg["DT"].mean(), 1), "GR_mean": round(seg["GR"].mean(), 1),
                 "max|refl|": round(float(np.abs(r).max()), 3),
                 "energy": ENERGY[w], "similarity": SIM[w]})
if rows:
    print(pd.DataFrame(rows).to_string(index=False))
