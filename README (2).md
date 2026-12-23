# Does a "good" reconstructed sonic log make a usable seismic-well tie? A 4-well audit in the F3 block (North Sea)

**Short answer:** not necessarily. In this dataset, a gamma-ray-based sonic reconstruction beat simple baselines on RMSE in every held-out well, yet produced almost no reflector-scale detail, so the synthetic seismogram built from it correlated with the seismic about as well as noise (0.03 vs 0.27 for the real sonic).

Data: OpendTect F3 Demo 2023 survey (4 wells: F02-1, F03-2, F03-4, F06-1; 3D seismic; horizon Demo 5 / FS7).
Scope: a single-basin audit with 4 wells. It is not a reservoir-characterization or porosity study.

## Question
When sonic (DT) or density (RHOB) logs are missing, how much does it hurt the seismic-well tie, and does ML reconstruction help?

## Findings

| # | Finding | Evidence |
|---|---|---|
| 1 | Raw Gardner underestimates measured density by 0.04-0.06 g/cc in all 4 wells. Refitting Gardner on the other 3 wells cuts RMSE by 44-68%. | leave-one-well-out, ~2,200 samples per well |
| 2 | Density barely changes the synthetic: a constant-density synthetic correlates 0.95-0.98 with the measured-density one. (Synthetic-to-synthetic, so it cannot rank Gardner-type fallbacks against each other.) | Step 5 |
| 3 | GR + depth gradient boosting predicts sonic better than a depth trend or a constant: mean RMSE 6.7 vs 9.4 / 9.8 us/ft, lower in all 4 wells (600-1400 m). Timing error over ~740 ms is a few ms for every method. | Steps 7, 9 |
| 4 | For a 300 m gap inside a logged interval, linear interpolation, ML, and anchored ML are indistinguishable (RMSE ~6.2 us/ft, ~4 ms timing error). | Step 8 |
| 5 | **A low-RMSE sonic is not a tie-ready sonic.** Mean tie correlation: true sonic 0.27, ML sonic 0.03, depth trend 0.03. ML recovers the 50 m trend (r = 0.75-0.93) but not reflector-scale variation (r = 0.02-0.12 after removing the trend). | Steps 10-11 |
| 6 | A wavelet estimated from 3 wells did worse on the 4th than a 40 Hz Ricker (mean |r| 0.22 vs 0.30). It overfits with this little data. | wavelet test |
| 7 | Polarity: in this seismic an impedance increase appears as a trough. A positive-peak Ricker correlates negatively at lag 0 in all 4 wells (e.g. -0.48 in F03-4), and in OpendTect's tie window (F03-4, MFS11-FS2, dip-steered cube, `stat 120` wavelet, whose central lobe is negative) the correlation is **+0.63 with Flip Wavelet Polarity off and -0.63 with it on**. | Steps 10, OpendTect |

### Horizon check at the wells (Demo 5 / FS7)

| Well | Horizon TWT (ms) | Energy | Similarity | Max log reflectivity (+-20 ms) |
|---|---|---|---|---|
| F02-1 | 941 | 979 | 0.87 | 0.005 |
| F03-2 | 644 | 2194 | 0.67 | 0.007 |
| F03-4 | 593 | 789 | 0.77 | 0.003 |
| F06-1 | 940 | 352 | 0.63 | 0.005 |

Attribute map ranges: Energy 180-4642, Similarity 0.54-0.92. The two quantities rank similarly across the 4 wells, but n = 4 and the reflectivity is a rough constant-density estimate. No well sits on a strong event, so the wells cannot validate the candidate bright spot mapped on the horizon (figure 04, in-line `[FILL]`).

## Limitations (please read)
- **4 wells.** Each well is one data point; leave-one-well-out gives 4 folds. No significance tests are claimed.
- **Density data.** `RHOB:1` is derived from DT (Gardner) in F02-1 (r = 1.00) and flat-filled in places; measured density (`RHOB:2`) covers only ~340 m per well. I assumed `RHOB:2` is a real measurement because of its low flat-run fraction and different shape, which I did not confirm against the source documentation.
- **Synthetics.** My Python synthetics use constant density, fixed zero-phase Ricker, one trace, one 740 ms window, no local stretch. The true-sonic tie is only moderate (0.18-0.49 by well); OpendTect's tie with a statistical wavelet reached 0.63 in F03-4, so part of that ceiling comes from my simplified settings.
- **Inputs.** F3 has no NPHI or resistivity here, so the reconstruction uses only GR and depth.
- **Shallow section.** Sonic starts 300-600 m down in every well; the time-depth table above that is extrapolated at a constant velocity and cannot be checked without checkshots.
- **Candidate features.** High-energy areas are candidates only; energy is raised by any strong or thick reflector and I make no fluid claim.
- **Uncertainty band.** The +-9 ms timing band contained the true error in 4/4 wells, which is weak evidence of calibration with 4 wells.

## Reproduce
```
pip install lasio pandas numpy matplotlib scikit-learn segyio scipy
```
Put LAS files in `wells/` and the OpendTect exports (`*_5x5.sgy`, time-depth tables `f201`, `f03-2`, `f03-4`, `f06-1`) in `tie_data/`. Raw data are not included; check the survey's licence before committing any. Scripts, in order:
`01_audit` -> `02_plot` -> `03_truth_check` -> `04_lowo_density` -> `05_synthetic_impact` -> `06_dt_lowo` -> `07_dt_window` -> `08_gap_fill` -> `09_whole_well` -> `10_tie` -> `11_tie_sonic_versions` -> `12_well_at_horizon`.
`a1.py` matches an exported horizon file to well coordinates (rename it, for example `13_horizon_at_wells.py`).

## Next steps (not done)
- Volve or FORCE 2020 wells to test whether resistivity/density inputs restore reflector-scale skill in the sonic prediction.
- Estimated wavelet and local stretch-squeeze in the tie, using real density.
- Petrel/Kingdom workflow comparison.

## Figures
`figures/01_timestructure_Demo5.png`, `01b_timestructure_Demo1.png`, `02_energy_Demo5.png`, `03_similarity_Demo5.png`, `04_inline_candidate_feature.png`
