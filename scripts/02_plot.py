import lasio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent.parent
wells_dir = base / "wells"
out_dir = base / "outputs"
out_dir.mkdir(exist_ok=True)

for f in sorted(wells_dir.glob("*.las")):
    las = lasio.read(f)
    df = las.df()
    print("\n", f.name, "| depth unit:", las.curves[0].unit,
          "| range:", round(df.index.min(), 1), "to", round(df.index.max(), 1))

    # --- log plot: 5 tracks ---
    fig, ax = plt.subplots(1, 5, figsize=(14, 9), sharey=True)
    ax[0].plot(df["GR"], df.index, "g");              ax[0].set_title("GR (API)")
    ax[1].plot(df["RHOB:1"], df.index, label="RHOB:1")
    if "RHOB:2" in df.columns:
        ax[1].plot(df["RHOB:2"], df.index, "r", label="RHOB:2")
    ax[1].set_title("RHOB (g/cc)");                   ax[1].legend(fontsize=7)
    ax[2].plot(df["DT"], df.index, "b");              ax[2].set_title("DT (us/ft)")
    ax[3].plot(df["PHI"], df.index, "k");             ax[3].set_title("PHI")
    ax[4].plot(df["IMP:1"], df.index, "m");           ax[4].set_title("IMP:1")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].invert_yaxis()
    ax[0].set_ylabel("Depth")
    fig.suptitle(f.name)
    plt.tight_layout()
    plt.savefig(out_dir / f"{f.stem}_logs.png", dpi=120)
    plt.show()

    # --- Gardner check: is RHOB just computed from DT? ---
    d = df[["DT", "RHOB:1"]].dropna()
    vp = 304800 / d["DT"]                  # us/ft -> m/s
    rho_gardner = 0.31 * vp ** 0.25        # Gardner, g/cc
    diff = (d["RHOB:1"] - rho_gardner).abs()
    print("corr(RHOB, Gardner from DT):", round(np.corrcoef(d["RHOB:1"], rho_gardner)[0, 1], 4))
    print("mean abs diff (g/cc):", round(diff.mean(), 4))