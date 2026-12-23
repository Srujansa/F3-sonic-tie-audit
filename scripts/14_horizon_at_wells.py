import numpy as np
import pandas as pd

path = r"C:\Users\Mohankumar Nyamagoud\Downloads\F3_Project\tie_data\demo5_export.txt"

WELLS = {
    "F02-1": (362, 336, 606554.00, 6080126.00),
    "F03-2": (722, 848, 619101.00, 6089491.00),
    "F03-4": (442, 1007, 623255.98, 6082586.87),
    "F06-1": (244, 387, 607903.00, 6077213.00),
}

print("--- First 5 lines (check column order) ---")
with open(path, "r") as f:
    for _ in range(5):
        print(f.readline().rstrip())

rows = []
with open(path, "r") as f:
    for line in f:
        parts = line.strip().replace(",", " ").split()
        if len(parts) < 3:
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue

df = pd.DataFrame(rows)
uses_xy = df[0].median() > 10000
print(f"\nLoaded {len(df)} rows | Matching by: {'X/Y' if uses_xy else 'Inline/Crossline'}")

for well, (inl, crl, x, y) in WELLS.items():
    d = np.hypot(df[0] - x, df[1] - y) if uses_xy else np.hypot(df[0] - inl, df[1] - crl)
    idx = d.idxmin()
    print(f"{well} (dist={d.loc[idx]:.1f}): {df.loc[idx].round(4).tolist()}")