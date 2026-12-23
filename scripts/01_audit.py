import lasio
import pandas as pd
from pathlib import Path

# folders are found relative to this script's location
base = Path(__file__).resolve().parent.parent      # ...\F3_Project
wells_dir = base / "wells"
out_dir = base / "outputs"
out_dir.mkdir(exist_ok=True)                        # creates outputs if missing

print("looking in:", wells_dir)
print("everything in wells folder:", [p.name for p in wells_dir.iterdir()])

files = sorted(p for p in wells_dir.iterdir() if p.suffix.lower() == ".las")
print("las files found:", len(files))

rows = []
for f in files:
    las = lasio.read(f)
    df = las.df()                      # index = depth, nulls become NaN
    for c in df.columns:
        s = df[c].dropna()
        unit = las.curves[c].unit if c in las.curves else ""
        rows.append({
            "well": f.name,
            "curve": c,
            "unit": unit,
            "valid_%": round(100 * len(s) / len(df), 1),
            "top": s.index.min() if len(s) else None,
            "base": s.index.max() if len(s) else None,
        })

audit = pd.DataFrame(rows)
print(audit.to_string(index=False))
audit.to_csv(out_dir / "curve_audit.csv", index=False)