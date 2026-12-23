import lasio
import numpy as np
from pathlib import Path

base = Path(__file__).resolve().parent.parent
wells_dir = base / "wells"

def gardner(dt_usft):
    vp = 304800 / dt_usft            # us/ft -> m/s
    return 0.31 * vp ** 0.25         # g/cc

def flat_fraction(s):
    """fraction of consecutive samples that are exactly equal (sign of filled data)"""
    s = s.dropna().values
    return round(float(np.mean(np.diff(s) == 0)), 3)

for f in sorted(wells_dir.glob("*.las")):
    df = lasio.read(f).df()
    print("\n====", f.name)
    print("flat-run fraction  DT:", flat_fraction(df["DT"]),
          "| RHOB:1:", flat_fraction(df["RHOB:1"]),
          "| RHOB:2:", flat_fraction(df["RHOB:2"]))

    d = df[["DT", "RHOB:2"]].dropna()
    print("overlap samples (DT & RHOB:2):", len(d))
    if len(d) < 10:
        print("not enough overlap")
        continue
    pred = gardner(d["DT"])
    err = pred - d["RHOB:2"]
    print("interval:", round(d.index.min(), 1), "to", round(d.index.max(), 1), "m")
    print("Gardner vs measured RHOB:2")
    print("  corr :", round(np.corrcoef(pred, d["RHOB:2"])[0, 1], 3))
    print("  bias :", round(err.mean(), 3), "g/cc (negative = Gardner too low)")
    print("  RMSE :", round(np.sqrt((err ** 2).mean()), 3), "g/cc")