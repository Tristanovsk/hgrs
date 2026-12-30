# Audit: gaseous absorption correction in hGRS (EnMAP, PRISMA) (2026-12-21)

Code: hGRS `develop` 2.2.1, 7f7ea80, read in a detached worktree at that commit. Gas physics comes from gasabs 0.4.1
(403a717, editable checkout `vrtc/gasabs`, branch main). This is a study note: read-only, nothing committed, no image
processed. Section 6 adds the end-to-end validation of the fixes against AERONET-OC (run p2, 2026-12-22).
Section 7 checks the H2O absorption against HITRAN line by line, section 8 tests the surface term of the water
vapour fit (2026-12-23), section 9 validates the non-negative surface in hGRS (run p3, 2026-12-28), section 10
checks the coupled water-vapour transmittances against SOS-ABS, section 11 the EnMAP band responses of the
water vapour fit, section 12 compares the TCWV with CAMS and reviews the water vapour results critically
(2026-12-28), and section 13 separates the air mass from the column with synthetic retrievals and tests the first
guess of the fit, offline and in hGRS (run h15, 2026-12-29), and section 14 gives the water vapour fit the
AERONET AOT instead of the CAMS one (run fixaot, 2026-12-30), and section 15 frees the spectral slope of the path
term (run slope, 2026-12-30).

Sources read:

- hGRS:
  - `hgrs/gas_coupling.py`, `auxdata.py`, `lut_tables.py`, `hgrs_kernel.py` (Product/Algo, WaterVapor, Aerosol),
    `hgrs_process.py`
  - `drivers/enmap.py`, `drivers/prisma.py`, `spectral_sensitivity.py`
  - `config/default_config.yml`, `config/atmospheric_correction.py`
  - `docs/source/methods.rst`, `CHANGELOG.md`
  - markdown cells of `coupling_01/02/03*.ipynb` and `o2a_enmap_closure.rst`
- gasabs: `terms.py` (`TermTransmittance`, what hGRS calls), `transmittance.py` (`O2LineByLine`), `h2o.py`
  (`H2OReptran`), `data/registry.yml`, `gas_coupling_ppld.csv`, `gas_coupling_ppld_fullrange.csv`

Numbers marked *(audit)* were computed for this note with the hGRS and gasabs code, using:

- `gasabs.TermTransmittance` / `hgrs.gas_coupling.GasTransmittance`, convolved with `hgrs.spectral_sensitivity.Gaussian`;
- EnMAP-like Gaussian bands: FWHM 7.5 nm below 1000 nm, 10.5 nm above;
- two-way air mass M = 2.31 (SZA 40 deg, VZA 5 deg), P = 1013 hPa;
- O3 300 DU (6.42e-3 kg m-2), NO2 3e-6 kg m-2, CH4 9.9e-3 kg m-2, TCWV W = 20 kg m-2, AOT550 0.1.

The scripts are `validation/gas_audit/audit1.py`, `audit2.py` and `audit3.py` (band centres in `bands.npy`); run
them from that folder, with `PYTHONPATH` pointing to an hGRS checkout at 7f7ea80.

Numbers marked *(estimate)* are order-of-magnitude reasoning, not runs.

## 1. Gas treatment in hGRS 2.2.1 (code checked)

Defaults (`default_config.yml`):

- `gas_coupling: path_length`
- `o2_model: lbl_o2b`
- `gas_coupling_table: null`, i.e. `gas_coupling_ppld.csv`, 7 windows in 684-990 nm
- `gas_absorption_scattering_coefficient` (kappa) = 0.35
- water vapour fit over 931-1060 nm
- `h2o_model` is not set, so gasabs uses `'mean_tau'`

| Step | Gases | Transmittance | Code |
|---|---|---|---|
| `Tg_other` (whole TOA signal, coarse and full resolution) | O3, NO2, CH4 (CAMS columns); CO + kappa (CO2 + O2 + O4) x P/1000; line-by-line O2 in O2-B | direct beam, scene-mean air mass; exp on the fine grid (~0.05 nm), then Gaussian SRF; kappa = 1 inside the windows, 0.35 outside | `hgrs_kernel.py:951-968`, gasabs `terms.py:138-146, 229-240` |
| `Twv_raster` (whole signal) | H2O | exp(-M W tau_h2o), fine grid then SRF, linear in W between nodes 0..60 | `lut_tables.py:95-144`, `hgrs_kernel.py:1028-1053` |
| path reflectance `f_path = T_atm/T_dir` | all the gases | photon path-length model in the 684-990 nm windows; 1 outside them | `hgrs_kernel.py:1068-1110`, used `hgrs_process.py:451` |
| water-leaving `f_w = T_dir/T_w` | all the gases | photon path-length model 'w' in the windows; 1 outside | `hgrs_process.py:464` |
| sunglint | via `Tg_other` x `Twv` | direct beam | `hgrs_process.py:455-461` |
| aerosol fit | data / (`Tg_other` `Twv`), LUT Rdiff x `f_path_mean` (first-guess AOT) | | `hgrs_kernel.py:1948-1951` |
| TCWV fit (coupled) | path: conv(`T_atm`)/`Tg_other`; surface: `Twv` | | `hgrs_kernel.py:1660-1676, 1321-1326` |

Band absorption (%), direct beam, kappa = 1 for CO2/O4/O2 *(audit)*:

| band (nm) | O3 | NO2 | O4 | O2 (REPTRAN) | CO2 | CH4 | N2O (not used) | H2O (W=20) |
|---|---|---|---|---|---|---|---|---|
| 477 | 1.09 | 0.30 | 1.22 | | | | | 0.02 |
| 577 | 8.28 | 0.04 | 2.80 | | | | | 0.50 |
| 630 | 6.14 | 0.01 | 1.93 | 1.70 | | | | 0.73 |
| 687 | 2.22 | | | 19.9 | | | | 0.88 |
| 762 | 0.54 | | | 51.2 | | | | |
| 820 | 0.31 | | | | | | | 31.7 |
| 1075 | | | 2.49 | 0.04 | | | | 2.81 |
| 1270 | | | | 18.7 | | | | 0.72 |
| 1600 | | | | | 7.1 | 0.01 | | 0.77 |
| 2060 | | | | | 69.1 | | | 12.6 |
| 2200 | | | | | | 7.7 | | 13.5 |
| 2250 | | | | | | 9.9 | 0.67 | 0.82 |
| 2300 | | | | | | 20.6 | 0.05 | 3.8 |

## 2. Findings, by expected effect on Rrs

### H1 - kappa = 0.35 on O4, CO2 and O2 outside the 684-990 nm windows, for all the terms (glint and water-leaving included) [bug / inconsistency, HIGH]

**Evidence:**

- `default_config.yml:57-59`: "factor kappa of CO2, O2 and O4 ... (outside the windows ... where kappa = 1)",
  `gas_absorption_scattering_coefficient: 0.35`.
- gasabs `terms.py:142`: `kappa = np.where(self.coupled, 1., self.coef_abs_scat)`. It enters `tau_background`,
  which feeds the `'dir'` term (`terms.py:236-239`), and so `Tg_other` (`hgrs_kernel.py:963`). `Tg_other` divides the
  whole signal (`hgrs_kernel.py:980-1000`, `hgrs_process.py:405`). Outside the windows `f_path = f_w = 1`.
- So the sun glint and the water-leaving signal, which follow the direct path (kappa = 1 is exact for them), get
  only 35 % of the CO2/O4/O2 optical thickness.
- Why 0.35: `coupling_03` justifies kappa = 0.35 only as a compensation of the REPTRAN O2-A band being too deep,
  "between the transmittance of the path reflectance and that of the surface term". In 2.2.1, O2-A sits inside the
  windows (kappa = 1), so the factor no longer does that job anywhere.
- What it still applies to:
  - O4: a continuum, so the mean-tau REPTRAN is not too deep;
  - CO2 at 1.6 and 2.0 um: the fullrange table gives eta_atm = 1.055 and eta_w = 1.01 for CO2-1600, and radcalnet_oc
    gives 1.04 (GRS audit G4);
  - O2 at 1270 nm and the O2 gamma band (628 nm).

**Impact:** change of `Tg_other` from kappa = 1 to 0.35 (that much of the signal is left uncorrected) *(audit)*:

| band (nm) | 477 | 577 | 630 | 1050* | 1075* | 1200* | 1270 | 1575 | 1600* | 1605 | 1650* | 2040 | 2060 | 2080 | 2150* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| % | 0.80 | 1.86 | 2.38 | 1.09 | 1.68 | 0.37 | 12.8 | 6.7 | 4.8 | 6.9 | 0.72 | 11.5 | 87 | 15.4 | 0.36 |

(*) aerosol fit band.

- **Visible:**
  - Rcorr = Rtoa/Tg - Rdiff is too low by Delta x Rtoa, so **Rrs is too low**.
  - Size, with Rtoa = 0.12 / 0.07 / 0.05 at 477 / 577 / 630 nm: about -4e-4, -5e-4 and -5e-4 sr-1 if the whole signal
    should have kappa ~1 *(estimate)*.
  - If the O4 of the path reflectance has an eta of ~0.7 (O4 is concentrated near the surface), the error is about
    half that: -2e-4 to -5e-4 sr-1 in 477-630 nm.
  - This is 5-20 % of a typical coastal Rrs. It has the sign of the visible bias seen in GRS at AAOT.
- **SWIR:**
  - The 1600 nm fit band is under-corrected by 4.8 %. With a 0.02 glint reflectance, that leaves -1e-3 in Rcorr, so
    **Rrs(1575-1605) is about -3e-4 sr-1** *(estimate)* and the AOT/glint fit is distorted.
  - The 2040-2080 nm bands are not in `excluded_wavelength_ranges_nm` (that range ends at 2033). Their Rrs is
    corrected by a factor 0.5 (2060 nm: `Tdir` 0.50 instead of 0.26). The Rrs there is meaningless.

**Fix:**

1. Set kappa = 1 (the default `Gases.coef_abs_scat` of gasabs is already 1 for CO2).
2. Or make `gas_coupling_ppld_fullrange.csv` the default: windows cover 364-2500 nm, so kappa = 1 everywhere, and the
   path gets eta per window.
3. Extend the 1778-2033 exclusion to ~2090 nm (CO2 2.0 um).
4. Check the effect on the retrieved AOT (the 1050, 1075 and 1600 fit bands change by 1-5 %) before judging the
   change on visible statistics.

### H2 - H2O absorption from Beer's law on the 1 cm-1 mean optical thickness (`h2o_model='mean_tau'`): absorption too strong, by an amount that differs between bands [approximation -> inconsistency, HIGH]

**Evidence:**

- `gas_coupling.py:62-64` does not pass `h2o_model`, and `lut_tables.py:100-101` builds
  `Twv = exp(-M W tau_h2o)` from the mean optical thickness.
- gasabs `h2o.py:4-7`: "`exp(-m tau)` of that mean absorbs too much where the lines saturate ... the column that
  gives the transmittance is 0.7-0.9 times the true one".
- CHANGELOG 2.2.1: "hGRS does not set it".
- `coupling_01` notebook: T_hGRS/T_SOS = 0.82-0.96 on the direct beam (REPTRAN stronger than the CKD).

**Impact:** absorbed fraction, mean_tau / representative REPTRAN *(audit)*:

| band | 720 | 730 | 820 | 940 | 1075 | 1100 | 1200 | 1300 | 1700 | 2010 | 2060 | 2150 | 2200 | 2250 | 2300 | 2350 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ratio | 1.16 | 1.19 | 1.25 | 1.04 | 1.13 | 1.19 | 1.25 | 1.29 | 1.19 | 1.21 | 1.15 | 1.09 | 1.30 | 0.62 | 0.90 | 1.18 |

- **TCWV product:** at 940 nm, mean_tau gives the representative transmittance of 20 kg m-2 with **W = 16.8 kg m-2
  (-16 %)**. The direct-beam retrieval is therefore biased low by ~10-16 % from the absorption model alone
  *(audit, 940 nm proxy for the 931-1060 fit)*.
- **Correction of the other bands:** with that W, the transmittance used is wrong because the saturation bias is not
  the same in every band. T_used / T_true - 1 *(audit)*:
  - 820 nm **-5.0 %**, 720 -2.1 %, 730 -1.6 %
  - 1100 -1.9 %, 1200 -3.1 %, 1300 -3.0 % (fit bands)
  - 2200 -1.5 % (fit and glint band), 2350 -2.5 %, 2010 -3.4 %
  - 1130 +2.9 %, 694 +1.2 %, 2300 +1.0 %
- A negative value means over-correction, so Rrs is too high.
- At 820 nm over dark water (Rtoa 0.02-0.03): **+3e-4 to +5e-4 sr-1** *(estimate)*.
- `coupling_02` observes this: the 817 nm residual band depth turned **positive** in 2.0.0 (+1.0e-4 and
  +3.0e-4 sr-1).
- The SWIR fit bands (1200, 1300, 2200) are over-corrected by 1.5-3 %, which biases the aerosol/glint fit.

**Fix:**

- Expose `h2o_model` in the configuration and test `'representative'`:
  - same REPTRAN data, saturation and self-broadening handled;
  - gasabs supports it in `total`, `water_vapor` and the path-length terms;
  - `lut_tables._build_twv_lut` must use the same model (today it computes exp(M W tau) itself).
- Check the coupled windows against SOS-ABS after the switch. (The gasabs docstring at `terms.py:72` says the
  coefficient table was fitted with the mean optical thickness. It was not: the fit uses only the SOS-ABS CKD,
  see section 10.)
- Validate the TCWV against AERONET with both models.

**Validation (p2, section 6):** with `representative`, the TCWV is 1.56 times higher than with mean_tau and biased
**high** against AERONET (+9.4 kg m-2), while mean_tau is within 5 %. Over the 931-1060 nm fit window the model alone
accounts for x1.36, not the x1.19 of the 940 nm proxy above. Not adopted; see section 6.

**Line-by-line check (section 7):** against HITRAN line by line, the representative model is right and mean_tau is
not: from line-by-line spectra, mean_tau retrieves 0.68 times the true column and representative 0.93. The good
mean_tau result against AERONET hides a second, positive TCWV error over turbid water. Section 8 traces that error mostly to
the free linear surface term of the fit. In hGRS, `representative` with `surface: non_negative` gives r 0.94 but
a slope of 1.44 (section 9).

### H3 - Outside 684-990 nm the path reflectance keeps the direct-beam absorption (default table), in the aerosol fit bands too [approximation, MEDIUM-HIGH]

**Evidence:**

- `gas_coupling_ppld.csv` has windows only in 684-990 nm, so `f_path = 1` outside them (`terms.py:216-218`, and
  `_coupled` only touches the windows).
- The aerosol fit bands are 1000-2250 nm (`default_config.yml:114`). The fullrange table of the same gasabs gives
  coupled values there.

**Impact:** `f_path = T_atm/T_dir` from the fullrange table, i.e. how much the path is over-attenuated with the default
table *(audit)*:

| band | 1000 | 1050 | 1075 | 1100 | 1200 | 1300 | 1600 | 1650 | 1700 | 2150 | 2200 | 2250 | 2300 | 2350 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f_path | 1.008 | 1.007 | 1.022 | **1.183** | **1.157** | **1.108** | 1.001 | 1.009 | 1.022 | 1.020 | **1.059** | 1.012 | 1.048 | 1.211 |

- In the fit, the data/Td contain T_atm/Td x Rdiff_true, which is more than the LUT Rdiff. To match it, the fit raises
  the AOT or the glint.
- In 1100-1300 nm, an over-dark-water path that is 10-18 % too low **overestimates the AOT** *(estimate)*. That lowers
  the visible Rrs.
- The weight of these bands in the fit depends on glint.
- In the final Rrs: SWIR over-correction at the same bands.

**Fix:**

- Switch to `gas_coupling_ppld_fullrange.csv` (already in gasabs, hGRS option) after a validation run. This also fixes
  H1.
- Or drop 1100 / 1200 / 1300 nm from `fit_wavelengths_nm`, keeping the transparent 1000-1075, 1600-1650 and 2150-2250
  bands.

### H4 - O2-A: REPTRAN by compensation, mixed O2 models, Rrs kept in the band [approximation, MEDIUM]

**Evidence:**

- `o2_model: lbl_o2b` uses line-by-line O2 for < 730 nm (`terms.py:48, 92`) and REPTRAN in O2-A.
- Direct beam, band transmittance at 760 / 762 / 765 nm: REPTRAN 0.584 / 0.485 / 0.549, line-by-line
  0.646 / 0.571 / 0.643. REPTRAN absorbs 17-20 % more *(audit)*.
- O2-B, 687 / 690 nm: line-by-line 0.870 / 0.864, REPTRAN 0.784 / 0.766 (+67 % absorption).
- `o2a_enmap_closure.rst` documents that the good O2-A closure of the default "is a compensation": REPTRAN absorbs
  too much, by about the 9 % deficit of the EnMAP 763.7 nm band.
- The line-by-line table has no CIA and no line mixing (`registry.yml`).
- Only the 762 nm band has Tg < 0.5 (0.485) and is set to NaN (`hgrs_process.py:382`). Bands at 757-772 nm stay in
  the product.

**Impact:**

- The transmittance in O2-A is uncertain by ~10-20 % (model) and is sensor-specific.
- The Rrs of 755-772 nm is unreliable for turbid water.
- In the products, the 764 nm residual is +-1e-4 sr-1 (`coupling_03`), but by compensation.

**Fix:**

- Flag or exclude 757-772 nm in Rrs (or document it per band).
- Per-scene band-centre shift fit (notebook option 1).
- Move to `lbl` once the EnMAP band gain is settled.
- Add O2 CIA (A-band), or check that the O4 LUT covers it (REPTRAN o4 is ~0 at 760 nm, *audit*).

### H5 - Smile and band centres are not modelled [approximation, MEDIUM for PRISMA, LOW-MEDIUM for EnMAP]

**Evidence:**

- One centre per band:
  - EnMAP: `wavelengthCenterOfBand` (`enmap.py:157`);
  - PRISMA: `List_Cw_Vnir/Swir` (`prisma.py:135-136`).
- Gaussian SRF from the FWHM (`enmap.py:257`, `prisma.py:156`). The Cw matrices per column (PRISMA KDP_AUX, EnMAP
  smile coefficients) are not read.

**Impact:** dT/T for a +1 nm shift *(audit)*:

- O2-A: 760 nm **-10.6 %**, 765 nm **+11.6 %**, 770 nm +4.8 %
- O2-B: 687 nm -1.8 %
- H2O: 730 nm +3.1 %, 940 nm +4.8 %, 1100 nm -3.2 %, 1130 nm +5.7 %, 1300 nm -2.2 %
- 2010 nm +3.1 %, 2060 nm +1.6 %, 2150 nm -0.9 %, 2300 nm +0.6 %

Sensor smile:

- EnMAP: -0.11 to +0.27 nm across the swath at O2-A (closure note), i.e. +-1-3 % at 760-765 nm. In the water vapour
  fit (SWIR, 931-1060 nm): -0.27 to +0.28 nm, i.e. about +-7 % in TCWV across the swath (section 11).
- PRISMA SWIR: smile range 5.6-7.7 nm across track (`swir_sensor_bands.csv` of the SOS repo, from the L1 Cw matrices),
  i.e. **+-3 nm**. That gives across-track errors of ~5-10 % at 1100/1300/2010-2060 nm and ~2 % at 2300 nm, and
  striping in the SWIR Rrs and the glint correction.
- PRISMA VNIR smile: not checked.

**Fix:**

- PRISMA: compute `Tg_other`/`Twv` per column group (e.g. 10 groups) from the Cw/FWHM matrices.
- EnMAP: optional per-scene shift (H4).

### H6 - Background gases: CO2 fixed, N2O omitted, O4 scaled as P [inconsistency, LOW-MEDIUM]

**Evidence:**

- CO2 is the REPTRAN background column x P/1000 (`terms.py:146`). The VMR of the LUT is not recorded (`co2` has no
  attributes; `registry.yml`: "libRadtran REPTRAN (fine)", origin radcalnet_oc 0e0a5cc).
  - libRadtran AFGL profiles carry 330 ppm, so the LUT is probably 330-360 ppm. **Not verified.**
  - The 2025 value is ~425 ppm, i.e. +18-29 % of CO2 tau. CO2 absorbs 7.1 % at 1600 nm, so that adds 1.3-2 % of
    absorption missed (on top of H1).
- `gas_lut.n2o` exists but is not used (`tau_uncoupled` and `tau_background` have no N2O): 0.67 % at 2250 nm (glint
  band), 0.14 % at 2150 nm *(audit)*.
- O4 is scaled as P instead of P^2: -2 % of O4 tau for 990 hPa against 1000; +18 % at 850 hPa (lake at 1.4 km).
  Small.
- The "CO2 = 360 ppm" of `auxdata.py:141-143` is only the reference of the Bodhaine Rayleigh optical thickness.
  360 -> 420 ppm changes the ROT by ~+3e-5 relative, which is negligible (Bodhaine formula: refractivity and molar
  mass).

**Fix:**

- Record the CO2 VMR of the LUT and scale CO2 by VMR(date)/VMR_LUT (CAMS `tcco2`, or a trend of 2.4 ppm/yr).
- Add N2O x P/1000.
- Use O4 x (P/1000)^2.

### H7 - Surface pressure: CAMS `sp` at the nearest grid point, no DEM, metadata says DEM [inconsistency / doc, LOW]

**Evidence:**

- `hgrs_kernel.py:452`: `self.pressure = float(cams_data.sp) * 1e-2`.
- `psl = 1013` and `altitude = 0` (`:456-457`) are never used, and `get_pressure` (`:897`) is never called.
- `hgrs_process.py:633` writes `'computed from CAMS and DEM (see DEM metadata)'`, while `:655` writes
  `attrs['DEM'] = 'not available'`.

**Impact:**

- CAMS orography at ~40 km: on coastal cells it lowers `sp` by 5-25 hPa. The gas effect is small: -23 hPa gives
  `Tg_other` +0.3 % at 760 nm, +0.5 % at 762 nm, +0.12 % at 687 nm *(audit)*. The REPTRAN cells are saturated, so
  the dependence on P is weak.
- The larger effect is on the Rayleigh (out of scope; see the GRS DEM-pressure branch).

**Fix:** use CAMS `msl` with the DEM height of the water surface (as in the GRS branch), and correct the attribute.

### H8 - `T_d` = conv(T_g) x conv(T_wv) instead of conv(T_g T_wv), and f_path defined on the latter [approximation, LOW]

**Evidence:**

- `Tg_other` and `Twv_raster` are convolved separately and multiplied (`hgrs_process.py:405, 431-434`).
- `f_path = T_atm/T_dir` and `f_w = T_dir/T_w` use `T_dir = conv(total 'dir')` (`hgrs_kernel.py:1101-1105`).
- The docstring (`:1071`) says T_d = T_g T_wv.

**Impact:** D/A - 1 *(audit)*:

- 684-990 nm: <= 0.04 %, except 690 / 694 nm (-0.30 / -0.28 %), which enters Rrs as the factor D/A;
- 2060 nm: -1.2 %; 2350 nm: -3.5 %; 2010 nm: +14.6 % (excluded band).

**Fix:** divide by conv(total 'dir') (already computed in `get_coupling_factors`) instead of the product.

### H9 - TCWV: linear interpolation of the band transmittance between W nodes 5 kg m-2 apart [approximation, LOW]

**Evidence:**

- `TWV_TCWV = [0,1,2,5,7.5,10,12.5,15,20,...,50,60]` (`lut_tables.py:19`).
- Linear interpolation in the fit (`Solver.interp_linear`, `hgrs_kernel.py:1124-1139`) and in the correction
  (`:1047`).

**Impact:** at the mid-node T is too high *(audit)*. Because the fit and the correction use the same table, W
partly compensates.

| W (kg m-2) | 720 nm | 820 nm | 940 nm | 1130 nm |
|---|---|---|---|---|
| 17.5 | +0.15 % | +0.18 % | +1.3 % | +2.0 % |
| 55 | | | +1.6 % | +3.0 % |

**Fix:**

- Correction: compute exp(-M W tau) at the unique rounded W directly (cheap; done for the coupling factors already).
- Fit: interpolate ln T, or use a denser grid.

### H10 - Band transmittance not weighted by the solar irradiance [approximation, LOW]

**Evidence:** `Gaussian.convolve` averages T with the SRF only (`spectral_sensitivity.py:177-197`). F0 is weighted
only when convolving F0 itself.

**Impact:** conv(F0 T)/conv(F0) against conv(T): -0.79 % at 940 nm, -0.54 % at 765, -0.36 % at 762, -0.34 % at 820,
-0.38 % at 2060; < 0.25 % elsewhere *(audit)*.

**Fix:** weight by the TSIS spectrum (the one used to compute Rtoa).

### H11 - Validity of the coupling and of the air mass [approximation, LOW]

- The ppld coefficients are clipped to m 2.08-4.84 (SZA up to ~73 deg at nadir), AOT 0.05-0.4 and
  U 0.5-4 g cm-2 (5-40 kg m-2) (`gas_coupling_ppld.csv`, columns m_min..h2o_max). Tropical columns above 40 kg m-2
  and high-latitude scenes are extrapolated as constants. Log a warning.
- The air mass is plane-parallel 1/mu0 + 1/muv (`hgrs_kernel.py:745`), at the scene mean for all the pixels. This is
  < 1 % in air mass up to SZA 70 deg *(estimate)*. The IPSS curvature factor is applied to I only (`lut_tables.py`,
  `default_config.yml:21-24`).

### H12 - Latent bugs in the correction helpers [bug, LOW: not reached in `Process.execute`]

- `hgrs_kernel.py:991`: `self.get_gaseous_transmittance(self.air_mass_mean)`, but the method takes no argument
  (`:951`). This is a TypeError when `other_gas_correction` is called before `get_gaseous_transmittance`.
- `hgrs_kernel.py:1015-1016`: `water_vapor_correction` checks `attrs['other_gas_correction']` instead of
  `'water_vapor_correction'`. It only works because xarray 2026.9 keeps the attributes of the first operand. It is a
  KeyError if the other gases were not corrected.

### H13 - Documentation [doc, LOW]

- `hgrs_kernel.py` docstring ("Spectral convolution"): it says the gas transmittance uses a super-Gaussian of
  exponent 3. The code uses `Gaussian` (`sensor_description.py:22`, `enmap.py:257`, `prisma.py:156`). The `expon`
  argument of `Product` is unused.
- L2 attributes:
  - `to3c` and `tno2c` have `unit ''` (`hgrs_process.py:638, 644`); it should be kg m-2.
  - `tch4c` is not written to the product.
  - The `pressure` source (H7) is wrong.
- `ProductCorrectionConfig` defaults (`decoupled`, `reptran`) and `WaterVaporConfig` (800-1300 nm) differ from the
  YAML. This is documented (`atmospheric_correction.py:54-57`), but an `AppConfig` built in code without the YAML
  silently gets the 1.2.0 physics.
- `methods.rst`:
  - It says "outside the windows, all the gases keep the direct-beam air mass" without repeating that kappa = 0.35
    applies there to all the terms (H1).
  - It says the reflectance is divided by T_wv "with W of the nearest mega-pixel", while the code interpolates
    `Twv_raster` linearly by blocks.

### H14 - PRISMA: the water vapour fit range crosses the detectors (suspicion) [inconsistency, LOW-MEDIUM, not verified]

- `prisma.py:139-148` drops the VNIR bands from the first SWIR band on (~943 nm per the comment). VNIR bands at
  931-943 nm therefore remain in the 931-1060 nm fit.
- The fit range was chosen to "keep to one detector" (`default_config.yml:85-87`), and these VNIR bands sit in the
  deep part of the 940 nm band.
- No PRISMA L1 was opened to check the band list.

**Fix:** for PRISMA, start the range at the first SWIR band (or drop the SWIR bands below 960 nm and keep VNIR).

## 3. What looks correct

- **Band transmittances:** exp(-M tau) is evaluated on the fine grid (0.016-0.09 nm in the VNIR) and then averaged
  over the SRF. It is not Beer's law on a band-mean tau. The remaining sub-grid saturation is H2 for H2O; for O2-B
  it is solved by the line-by-line O2, which averages exp within the cells (`O2LineByLine`).
- **Line-by-line O2:** applied with the total two-way air mass (not a product of one-way transmittances) and scaled
  by M P / P_ref.
- **Units:**
  - CAMS `gtco3`, `tcno2` and `tc_ch4` (kg m-2) match the LUT normalization ("optical thickness for 1 kg/m2").
  - TCWV is in kg m-2, converted to g cm-2 (/10) for the coupling coefficients (`hgrs_kernel.py:1063`,
    `terms.py:178, 218`).
  - The REPTRAN background is at 1000 hPa and scaled by P/1000.
- **Term split** in `Process._execute`:
  - Rrs = [Rtoa/T_d - f_path Rdiff - Rdir] f_w / pi / (Ttot_Ed Ttot_Lu^1.05) matches R_toa = T_atm Rdiff + T_d Rdir +
    T_w pi Rrs T t.
  - The glint keeps the direct beam; the OSOAA LUTs (Rdiff, Ttot) contain no gas, so there is no double counting.
  - f_path is applied in the aerosol fit (scene median) and in the final correction. It is computed again with the
    retrieved AOT (`hgrs_process.py:395-397`).
- **Water vapour, retrieval against correction:** the same `Twv` table (fit surface term and correction), the same
  `T_atm` for the path term, the same rounded and smoothed W for `Twv_raster` and `f_path`/`f_w`. The coupled fit
  divides `T_atm` by `Tg_other`, consistent with data that were already divided by `Tg_other`.
- **Masking:** bands with Tg x Twv < 0.5 are set to NaN.
- **Detector overlap:** the EnMAP 931-1060 nm fit uses SWIR bands only (`vnir_idx[:-13]`).
- **O3 and NO2:** direct beam, kappa = 1. Correct for O3 (stratospheric; fullrange eta O3-VIS 1.15 path, 1.03 w).
  NO2 has no coupling data (same remark as GRS G5).
- **CH4:** CAMS column with kappa = 1, direct beam (the fullrange eta of CH4-2300 is 0.93 for the path and 1.01 for
  w).

## 4. Not checked

- The CO2 VMR (and the temperature and profile) of the REPTRAN LUT: no generator in gasabs or radcalnet_oc.
- REPTRAN against CKD/line-by-line outside 684-990 nm for H2O: the radcalnet_oc tables were not opened; GRS audit G3
  reports 25-40 % at 720/900/2150 nm, the same sign as H2.
- PRISMA band list at the VNIR/SWIR overlap and the PRISMA VNIR smile.
- No end-to-end run, so the Rrs impacts above are estimates. *Since done for EnMAP against AERONET-OC: section 6.* The AOT response to H1/H3 needs a sensitivity run on a
  cached scene (Lucinda and Brasil EnMAP scenes of the notebooks) with:
  - (a) kappa = 1;
  - (b) the fullrange table;
  - (c) `h2o_model='representative'`;
  - (d) all three together.

## 5. Proposed order

1. H1 + H3 together (fullrange table, so kappa = 1 everywhere) plus the 2033 -> 2090 nm exclusion, as one sensitivity
   run. Report the AOT, Rrs(440-670) and Rrs(1600) shifts.
2. H2 (`h2o_model` setting, `Twv` built with the same model), with a TCWV check against AERONET.
3. H5 for PRISMA (per-column transmittance) and H4 (O2-A flag or shift fit).
4. Small items: H6-H13.

## 6. Validation against AERONET-OC (run p2, 2026-12-22)

Run p2 tested fixes (a)-(d) of section 4 end to end on the EnMAP AERONET-OC matchups.

**Setup:**

- Code: hGRS b70f7c4 (branch `feature/h2o-model-setting`, on top of the vnir_ramp default 4d0153e), which adds the
  setting `product: h2o_model` (`mean_tau` by default; `representative` builds the `Twv` table of the water vapour fit
  with the same gasabs model as the correction); gasabs 0.4.1 (403a717); aeronet_oc_db 91c4633. All pinned worktrees.
- Versions, each on 106 matchups (103 processed; the same 3 EnMAP inputs cannot be read in every version, as in p1):
  - `p2_base`: defaults (kappa 0.35, `gas_coupling_ppld.csv`, mean_tau). It reproduces p1_vnir_ramp exactly.
  - `p2_kappa1`: kappa = 1 (H1).
  - `p2_fullrange`: `gas_coupling_ppld_fullrange.csv` (H1 + H3).
  - `p2_h2o_rep`: `h2o_model: representative` (H2).
  - `p2_all`: all three.
- Statistics on the 61 matchups that pass the QC of `compare.py` (same set for all versions); in situ Rrs fQ.
- Configs, scripts and outputs: `/data/satellite/enmap/hgrs_validation` (`configs/p2_*.yml`, `README_p2.txt`,
  `compare_p2/`).

**Retrieved parameters:**

| version | AOT550 bias | AOT550 RMSD | AOT550 r | TCWV bias (kg m-2) | TCWV RMSD | TCWV r | TCWV slope |
|---|---|---|---|---|---|---|---|
| p2_base | -0.019 | 0.053 | 0.819 | -0.71 | 9.8 | 0.75 | 0.86 |
| p2_kappa1 | -0.020 | 0.053 | 0.820 | -1.70 | 9.8 | 0.70 | 0.73 |
| p2_fullrange | -0.021 | 0.053 | 0.819 | -2.51 | 11.3 | 0.64 | 0.71 |
| p2_h2o_rep | -0.019 | 0.051 | 0.834 | +9.35 | 13.9 | 0.86 | 1.20 |
| p2_all | -0.018 | 0.050 | 0.833 | +6.38 | 12.7 | 0.85 | 1.17 |

**Rrs:** RMSD changes by at most 5e-5 sr-1 and r by at most 0.007 in every band, for every version. The biases (sr-1):

| nm | p2_base | p2_kappa1 | p2_fullrange | p2_h2o_rep | p2_all |
|---|---|---|---|---|---|
| 412 | -0.00087 | -0.00089 | -0.00092 | -0.00091 | -0.00098 |
| 443 | -0.00167 | -0.00154 | -0.00151 | -0.00188 | -0.00178 |
| 490 | +0.00111 | +0.00120 | +0.00130 | +0.00081 | +0.00098 |
| 560 | +0.00082 | +0.00084 | +0.00089 | +0.00081 | +0.00079 |
| 620 | -0.00012 | +0.00004 | +0.00006 | -0.00015 | -0.00003 |
| 667 | -0.00019 | -0.00015 | -0.00011 | -0.00018 | -0.00018 |
| 779 | +0.00021 | +0.00021 | +0.00017 | +0.00018 | +0.00017 |
| 865 | +0.00039 | +0.00039 | +0.00036 | +0.00038 | +0.00037 |

- MAPD: kappa1 and fullrange are 1-4 points worse at 412-620 nm. fullrange and all are 8-20 points better at
  779-865 nm.
- Median residual band depth at the station (sr-1):

| band (nm) | p2_base | p2_kappa1 | p2_fullrange | p2_h2o_rep | p2_all |
|---|---|---|---|---|---|
| 687 (O2-B) | -7.6e-5 | -5.9e-5 | -4.3e-5 | -2.3e-4 | -2.3e-4 |
| 720.5 (H2O) | -1.5e-4 | -2.5e-4 | -2.8e-4 | -3.9e-5 | -1.4e-4 |
| 763.7 (O2-A) | +2.5e-4 | +2.5e-4 | +2.5e-4 | +2.5e-4 | +2.1e-4 |
| 816.6 (H2O) | +5.1e-4 | +3.7e-4 | +3.7e-4 | +6.5e-4 | +5.1e-4 |
| 1268 (O2) | +5.9e-4 | +9.8e-4 | +9.7e-4 | +5.9e-4 | +9.5e-4 |

**Reading:**

- **H1 / H3 (kappa = 1, fullrange table):** the inconsistency is real in the code, but correcting it this way does not
  improve the products.
  - Rrs rises by 1-2e-4 sr-1 at 443-620 nm, which helps where the bias is negative (443, 620) and hurts where it is
    positive (490-560).
  - The TCWV gets worse: bias -0.7 -> -1.7 (kappa1) and -2.5 kg m-2 (fullrange), r 0.75 -> 0.70 and 0.64. fullrange
    reproduces the phase-0 result (-0.8 -> -2.5, r 0.74 -> 0.63).
  - The O2 1268 nm residual grows from 5.9e-4 to 9.7e-4 sr-1.
  - A fix would need gas-specific coupling outside the windows, with the 900-990 nm part of the default table kept.
- **H2 (representative H2O):** the TCWV goes from 0.95 to 1.56 times AERONET (median ratio of the retrievals 1.56,
  p10-p90 0.96-2.05), with a better correlation (r 0.75 -> 0.86) and a slightly better AOT.
  - Not a wiring bug. Synthetic spectra over the fit window (931-1060 nm, EnMAP-like bands, linear surface,
    direct-beam fit) give x1.36 from the model alone, at air masses 2.2 and 3.0. The coupled path term of the real
    fit adds the rest. At 940 nm alone the factor is 1.18-1.25 (10-20 kg m-2).
  - The representative transmittance is the more correct use of REPTRAN. Yet mean_tau, which should then be about
    27 % low, agrees with AERONET within 5 %. So either a compensating error exists elsewhere (spectral calibration,
    band response, coupling, REPTRAN H2O absorption itself), or the representative table is off.
  - Next: check H2O absorption over 931-1060 nm against line by line (HITRAN) or the SOS-ABS CKD, for both models.
- **Blue Rrs:** the -1.7e-3 sr-1 bias at 443 nm is not explained by any of these fixes.
- **Decision:** none of the fixes is adopted; the defaults stay (kappa 0.35, `gas_coupling_ppld.csv`, mean_tau). Section 7 revises the H2 part of this reading.

**Related check, NO2 (2026-12-21):** hGRS applies the direct-beam transmittance of the total CAMS NO2 column to the
whole signal. The SOS-ABS NO2 runs behind gasabs 0.5.0 `NO2Coupling` (branch `feature/no2-coupling`, 51de7af) show that
this makes rho_w too **high**: +1.4-2.7e-3 at 412 nm and +0.8-1.4e-3 at 443 nm per 1e16 molec cm-2 of tropospheric NO2
in 0-1 km (maritime aerosol, SZA 20-55; urban up to 3.8e-3; up to 1.9e-2 at SZA 70). With `NO2Coupling` the error drops
to 1-2e-5.

- At the matchups, the CAMS tropospheric excess above 3e15 molec cm-2 is largest at Kemigawa_Offshore (median 1.9e16),
  then Thornton_C-power, Chesapeake_Bay and AAOT (2.5-4e15, AAOT up to 1.15e16).
- Implied bias at 412 nm: about +1.1-1.5e-3 sr-1 in Rrs at Kemigawa and about +2e-4 sr-1 at the US and AAOT sites.
- So NO2 cannot explain the low blue Rrs: fixing it lowers the blue further.
- The gasabs NO2 optical thickness is 4-8 % below the SOS-ABS CKD (Bogumil cross sections) at 380-510 nm, a minor
  effect.

## 7. H2O absorption against line by line, 931-1060 nm (2026-12-23)

The p2 result left open which H2O absorption is right. H2OReptran was checked against libRadtran uvspec with
REPTRAN (gasabs tests), which uses the same data, so it is not an independent reference. This section builds one from
HITRAN.

**Reference:** `validation/gas_audit/h2o_lbl_tau.py`, the method of gasabs `make_o2_lbl_lut.py`:

- HITRAN lines of all the H2O isotopologues, 909-1081 nm (32 210 lines over 9350-10800 cm-1), fetched with HAPI;
- Voigt profiles with air and self broadening, wings of 25 cm-1, step 0.005 cm-1, vacuum wavenumbers;
- AFGL US standard profile, 0-25 km in 25 layers, scaled to 20 kg m-2;
- no continuum; self broadening computed at 20 kg m-2, then the optical thickness scaled linearly with the column.

`validation/gas_audit/h2o_lbl_compare.py` averages exp(-m tau) in the cells of the gaseous LUT and convolves with
EnMAP-like Gaussian bands (931-1061 nm every 10 nm, FWHM 11 nm). It then fits line-by-line spectra with each model,
`Twv(W) (a wl + b)` over 931-1061 nm, as the direct-beam fit of hGRS (without the coupled path term).

**Band transmittance:** absorbed fraction of each model divided by line by line, W = 20 kg m-2, air mass 2.2:

| band (nm) | 931 | 941 | 951 | 961 | 971 | 981 | 991 | 1001-1031 |
|---|---|---|---|---|---|---|---|---|
| mean_tau | 1.10 | 1.09 | 1.10 | 1.16 | 1.19 | 1.19 | 1.07 | 0.90-0.96 |
| representative | 1.02 | 1.04 | 1.02 | 1.00 | 1.00 | 0.98 | 0.94 | 0.88-0.95 |

Beyond 1001 nm the absorption is weak (T > 0.98) and both models absorb less than line by line.

**Column retrieved from line-by-line spectra (retrieved / true):**

| true W (kg m-2) | 5 | 10 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| mean_tau | 0.75 | 0.70 | 0.69 | **0.68** | 0.67 | 0.66 |
| representative | 0.99 | 0.96 | 0.94 | **0.93** | 0.90 | 0.89 |

- Air mass 3.0 gives the same within 0.01.
- Shifting the line-by-line wavelengths by -0.27 nm (air instead of vacuum) changes the ratios by 0.005 or less.
- The ratio of the two models, 0.93 / 0.68 = 1.37, matches the x1.36 of the synthetic test of section 6.

**The AERONET-OC matchups split the same way by site** (p2, median ratio to AERONET):

| site | n | representative | mean_tau |
|---|---|---|---|
| MVCO | 6 | 1.07 | 0.68 |
| Kemigawa_Offshore | 2 | 0.94 | 0.57 |
| Thornton_C-power | 1 | 1.05 | 0.68 |
| Chesapeake_Bay | 17 | 1.41 | 1.07 |
| AAOT | 18 | 1.63 | 0.91 |
| Bahia_Blanca | 5 | 1.90 | 1.52 |
| RdP-EsNM | 3 | 4.14 | 4.77 |

- At the clear-water sites the representative model agrees with AERONET, and mean_tau is low by about the 32 % that
  line by line predicts.
- At the turbid sites both models are too high.
- Over all the matchups, the excess (representative / AERONET) correlates with Rrs(865) (r = 0.39), not with the
  column (r = -0.30) or the AOT (r = -0.19).

**Reading:**

- H2 holds: mean_tau absorbs 9-19 % too much in the 931-981 nm bands, and the TCWV it retrieves is about 32 % low.
- Its agreement with AERONET (within 5 %) was a compensation: its -32 % offsets a positive error of the retrieval that
  grows with the water brightness.
- Hypothesis for that error, not tested: liquid water absorbs strongly around 970-1000 nm. Over bright, turbid
  water, the water-leaving signal has a dip there that the linear surface term `a wl + b` cannot follow, and the fit
  takes it for water vapour.
- Next:
  - test a surface term with liquid-water absorption, or a narrower fit window, on the turbid sites (done: section 8;
    the non-negative surface matters more than liquid water);
  - then switch to `h2o_model: representative`. The switch alone would make the TCWV too high over turbid water.

**Limits:**

- No water-vapour continuum. It is smooth and small at 940 nm (tau about 0.01 at 20 kg m-2), and the linear surface
  term mostly takes it up.
- Gaussian bands, not the EnMAP spectral responses.
- Direct-beam fit only, without the coupled path term of the hGRS fit.
- The line-by-line table (`h2o_lbl_tau.nc`, 5.6 MB) is not committed; `h2o_lbl_tau.py` rebuilds it in about 7 min.

## 8. Surface term of the water vapour fit, turbid sites (2026-12-23)

Section 7 left a positive TCWV error over turbid water, which grows with the water brightness. This section tests
whether the surface term of the fit causes it. The test is offline: the fit was rerun outside hGRS on the station TOA
spectra.

**Setup:** `validation/gas_audit/wv_surface_test.py`:

- EnMAP TOA spectra at the stations (`closure/ENMAP01*.nc` of the AERONET-OC validation). The matchups kept are the 60
  that have an AERONET TCWV and a TOA standard deviation at 865 nm below 15 %.
- Model fitted over 931-1060 nm: `T_atm(W) c wl^-n + T_w(W) s(wl)`, divided by the direct transmittance of the other
  gases. The transmittances come from `hgrs.gas_coupling.GasTransmittance` (hGRS b70f7c4, kappa 0.35, `path_length`)
  and are convolved with Gaussian bands at the product FWHM.
- Path reflectance `c wl^-n` with c and n free. hGRS instead uses `k R_path` from the LUT, so the `linear` column is
  not the p2 result.
- Surface terms `s`:
  - `linear`: `a wl + b`, as in hGRS by default;
  - `lin_nonneg`: the line between its values at the two ends of the window, both >= 0, as in hGRS
    `water_vapor: surface: non_negative`;
  - `flat`: a constant >= 0;
  - `water`: `A / (a_w + c)`, with A and c >= 0. Here a_w is the pure-water absorption of Roettgers et al. (20 C),
    averaged in the bands. It is the turbid-water NIR shape, Rrs ~ bb / a with bb flat;
  - `water_g`: `g + A / (a_w + c)`, which adds a flat glint or foam term.

**TCWV against AERONET (60 matchups):**

| surface term | representative: median ratio [p25, p75] | RMSD (kg m-2) | r | mean_tau: median ratio [p25, p75] | RMSD | r |
|---|---|---|---|---|---|---|
| linear | 1.98 [1.57, 3.10] | 23.8 | 0.60 | 1.59 [0.98, 3.10] | 20.1 | 0.46 |
| lin_nonneg | 1.27 [0.97, 1.53] | 10.3 | 0.93 | 0.78 [0.63, 1.01] | 5.8 | 0.92 |
| flat | 1.23 [0.88, 1.49] | 8.4 | 0.93 | 0.73 [0.63, 0.95] | 6.1 | 0.90 |
| water | 1.30 [0.95, 1.59] | 11.5 | 0.89 | 0.93 [0.71, 1.22] | 7.0 | 0.90 |
| water_g | 1.25 [0.98, 1.49] | 7.8 | 0.94 | 0.79 [0.63, 0.95] | 5.7 | 0.90 |

The median fit residual is 1.0-1.4e-4 for all the terms, so the TOA data cannot tell them apart.

**By site (representative, median ratio to AERONET, sorted by TOA reflectance at 865 nm):**

| site | n | rho865 | linear | lin_nonneg | flat | water | water_g |
|---|---|---|---|---|---|---|---|
| Kemigawa_Offshore | 3 | 0.012 | 3.07 | 1.07 | 1.22 | 1.30 | 1.19 |
| MVCO | 9 | 0.013 | 2.07 | 0.83 | 1.31 | 1.35 | 1.31 |
| Banana_River | 4 | 0.013 | 2.43 | 1.50 | 1.25 | 1.25 | 1.30 |
| Bahia_Blanca | 10 | 0.014 | 2.64 | 1.08 | 0.89 | 0.91 | 0.91 |
| Chesapeake_Bay | 19 | 0.015 | 1.66 | 1.43 | 1.29 | 1.40 | 1.38 |
| AAOT | 9 | 0.020 | 1.79 | 1.22 | 1.25 | 1.32 | 1.32 |
| RdP-EsNM | 3 | 0.027 | 6.79 | 0.63 | 0.32 | 0.87 | 0.87 |
| South_Greenbay | 2 | 0.031 | 1.93 | 1.33 | 1.26 | 1.26 | 1.26 |
| Lake_Okeechobee | 1 | 0.031 | 6.83 | 0.24 | 0.00 | 0.71 | 0.71 |

**Reading:**

- **The free linear term causes most of the error.** With the linear term, the slope is free to go negative across
  the window. The fit then trades surface slope for water vapour, and the TCWV is 2-7 times AERONET. Making the surface
  non-negative (or flat) halves the ratio and raises r from 0.60 to 0.93. The p2 fit, with `k R_path` fixed in shape,
  is less extreme (1.56 with representative) but has the same weakness.
- **Liquid-water absorption matters only at the brightest sites.** `water` and `water_g` change the result clearly
  only at RdP-EsNM and Lake_Okeechobee, where `flat` and `lin_nonneg` fall to 0-0.6 times AERONET. Elsewhere they
  are within about 0.1 of `flat`. So the hypothesis of section 7 is a second-order effect.
- **With mean_tau, a constrained surface makes the TCWV low:** 0.73-0.79 times AERONET, about the 0.68 that line by
  line predicts (section 7). `water` gives 0.93 only through its extra freedom. This supports section 7: mean_tau's
  agreement in p2 was a compensation by the linear term.
- **With representative, about x1.25 remains** with every constrained term, also at the clear sites (MVCO 1.31,
  Kemigawa 1.19 with `water_g`). The free path shape `c wl^-n` may take up part of the absorption. *Corrected
  2026-12-28:* this section first blamed the ppld coefficients, as fitted with mean_tau. They are not tied to an H2O
  model, and the gasabs coupling agrees with SOS-ABS (section 10).
- **Next:**
  - run p3 in hGRS: `p3_rep_nonneg` (`h2o_model: representative`, `water_vapor: surface: non_negative`) and the
    control `p3_nonneg` (mean_tau, non_negative) (done: section 9);
  - check the coupling against SOS-ABS (done: section 10, not the cause).

**Limits:**

- Offline fit, with a free path shape. The `k R_path` path term and the bounds of hGRS are not used.
- Gaussian bands, as in section 7.
- 60 matchups. The turbid sites with the largest effect (RdP-EsNM, Lake_Okeechobee) have 1-3 matchups each.
- The outputs (`wv_surface_<model>.csv`) are not committed. The script rebuilds them in about 6 min per model.

## 9. Validation of the non-negative surface in hGRS (run p3, 2026-12-28)

Run p3 tests the result of section 8 in hGRS itself, with the `k R_path` path term and the hGRS bounds.

**Setup:**

- Same code, pins and matchups as p2 (section 6): hGRS b70f7c4, gasabs 0.4.1 (403a717), aeronet_oc_db 91c4633;
  106 matchups, 103 processed, 61 passing the QC (the same set as p2).
- Versions:
  - `p3_nonneg`: `water_vapor: surface: non_negative`, mean_tau. It is the control.
  - `p3_rep_nonneg`: `water_vapor: surface: non_negative` and `product: h2o_model: representative`.
- Configs and outputs: `/data/satellite/enmap/hgrs_validation` (`configs/p3_*.yml`, `README_p3.txt`, `compare_p3/`).

**TCWV against AERONET (61 matchups):**

| version | H2O model | surface | bias (kg m-2) | RMSD | r | slope | median ratio |
|---|---|---|---|---|---|---|---|
| p2_base | mean_tau | linear | -0.71 | 9.8 | 0.75 | 0.86 | 0.95 |
| p2_h2o_rep | representative | linear | +9.35 | 13.9 | 0.86 | 1.20 | 1.56 |
| p3_nonneg | mean_tau | non_negative | -3.38 | **6.5** | 0.91 | 1.04 | 0.71 |
| p3_rep_nonneg | representative | non_negative | +2.10 | 10.1 | **0.94** | 1.44 | 1.17 |

**By site (median ratio to AERONET):**

| site | n | p2_base | p2_h2o_rep | p3_nonneg | p3_rep_nonneg |
|---|---|---|---|---|---|
| MVCO | 6 | 0.68 | 1.07 | 0.60 | 0.99 |
| Kemigawa_Offshore | 2 | 0.57 | 0.94 | 0.57 | 0.93 |
| Thornton_C-power | 1 | 0.68 | 1.05 | 0.57 | 0.92 |
| Banana_River | 4 | 0.81 | 1.49 | 0.56 | 0.82 |
| Chesapeake_Bay | 17 | 1.07 | 1.41 | 0.82 | 1.23 |
| AAOT | 18 | 0.91 | 1.63 | 0.81 | 1.30 |
| South_Greenbay | 2 | 1.18 | 2.17 | 0.97 | 1.50 |
| Bahia_Blanca | 5 | 1.52 | 1.90 | 0.65 | 0.89 |
| RdP-EsNM | 3 | 4.77 | 4.14 | 0.45 | 0.59 |

Lake_Erie, Lucinda and Venise have one matchup each (p3_rep_nonneg 1.77, 1.95, 1.75).

**Other products:**

- AOT550 RMSD: 0.053 (p2_base, p3_nonneg), 0.051 (p2_h2o_rep, p3_rep_nonneg).
- Rrs: RMSD within 6e-5 sr-1 of p2_base in every band. The biases move by less than 4e-5 sr-1, except at 490 nm
  (+1.1e-3 -> +7.5e-4 sr-1 with representative, as in p2).
- Residual band depth at the station, mean absolute value (sr-1):

| band (nm) | p2_base | p2_h2o_rep | p3_nonneg | p3_rep_nonneg |
|---|---|---|---|---|
| 687 (O2-B) | 2.2e-4 | 3.1e-4 | 2.2e-4 | 2.8e-4 |
| 720.5 (H2O) | 7.3e-4 | 6.0e-4 | 5.6e-4 | 4.9e-4 |
| 816.6 (H2O) | 1.18e-3 | 1.17e-3 | 0.59e-3 | 0.68e-3 |
| 1268 (O2) | 6.6e-4 | 6.7e-4 | 6.9e-4 | 7.0e-4 |

**Reading:**

- **The non-negative surface removes most of the turbid-water excess** in hGRS too: RdP-EsNM from 4.1-4.8 to
  0.45-0.59 times AERONET, Bahia_Blanca from 1.5-1.9 to 0.65-0.89. r rises from 0.75-0.86 to 0.91-0.94. The
  816.6 nm residual band depth is halved.
- **The mean_tau compensation is confirmed.** With the surface constrained, mean_tau gives 0.71 times AERONET, close
  to the 0.68 of line by line (section 7). Its RMSD is the lowest because its error is mostly a scale factor.
- **p3_rep_nonneg is right at the clear sites** (MVCO 0.99, Kemigawa 0.93, Thornton 0.92), as line by line predicts
  (0.93).
- **It is still too high where the column is large** (AAOT 1.30, Chesapeake 1.23, South_Greenbay 1.50; slope 1.44).
  This is the x1.25 of section 8. Its RMSD (10.1 kg m-2) is no better than p2_base despite r 0.94.
- Rrs and AOT do not change in a meaningful way: the TCWV change moves the correction of the water-vapour bands only.
- **Decision:** no default changed yet. `representative` + `non_negative` is the physically consistent pair, but its
  slope must be fixed first.
- **Next:** section 10 rules out the coupling of the 931-990 nm window. A refit of `gas_coupling_ppld.csv` "with the
  representative model", proposed here first, is not needed: the fit does not use REPTRAN.

## 10. Coupled water-vapour transmittances against SOS-ABS, 931-990 nm (2026-12-28)

Sections 8 and 9 leave a TCWV about 1.2-1.3 times AERONET with `representative`. They blamed the ppld coefficients,
as fitted with mean_tau. That premise is wrong:

- `gas_coupling_ppld.csv` is fitted by radcalnet_oc `scripts/sos_abs_coupling/ppld.py` on the SOS-ABS coupled
  simulations only (set v2, CKD 5 cm-1). Each CKD interval is a sum of exponentials, Tg(m) = sum a_j exp(-tau_j m),
  and the fit gives eta and s2 of the path distribution, T_X = sum a_j (1 + s2 eta m tau_j)^(-1/s2). No REPTRAN H2O
  model enters the fit.
- With `representative`, gasabs applies that path model at each REPTRAN representative wavelength before the band
  average (`H2OReptran.transmittance_path_length`), the same monochromatic assumption as the fit.
- A refit "with representative" would give the same table. The gasabs docstring of `TermTransmittance`
  (`h2o_model`: "The coefficient table was fitted with the mean optical thickness") and the README line that says the
  same are misleading and should be reworded.

This section checks the coupling itself against SOS-ABS.

**Method:** `validation/gas_audit/ppld_sos_check.py`:

- SOS-ABS set v2 over 890-990 nm, the end of the simulated range: H2O 5, 20, 40 kg m-2; SZA 20-70; AOT 0.05-0.4;
  VZA 5, 15, 30 deg, azimuth 90 and 180; albedo 0.03 and 0.1. 378 cases.
- EnMAP-like Gaussian bands, FWHM 8 nm, centres 935-970 nm.
- Coupling factor per band and term, F = ln T_term / ln T_dir, from SOS-ABS (T_atm = R0_abs / R0_noabs,
  T_w = dR_abs / dR_noabs, T_dir = CKD direct beam) and from gasabs at the same W, air mass and AOT.
- CKD and REPTRAN absorb differently (at 955 nm, W 20, air mass 2, the SOS-ABS band transmittance is 0.28 against 0.34), so a direct comparison of the spectra would
  mix the absorption and the coupling. The TCWV effect of the coupling alone is therefore computed on synthetic
  spectra: gasabs direct transmittance raised to the SOS-ABS factors, y = Tdir(W)^F_atm R0 + Tdir(W)^F_w dR, fitted
  with the gasabs coupled model `T_atm(W) k R0 + T_w(W) s(wl)` (k free, linear or non-negative s).
  W_ret / W_true = 1 means the gasabs coupling is right.

**Coupling factors (median):**

- Water-leaving term: SOS-ABS 1.006-1.032, gasabs 1.008-1.031. They agree.
- Path term: SOS-ABS 0.39-0.59, gasabs 0.42-0.63 with `representative`, 0.40-0.61 with mean_tau. gasabs is a little
  low at SZA 20 (0.45 against 0.59) and a little high at SZA 70 and AOT 0.4.

**TCWV retrieved / true, coupling error only (non-negative surface; the linear surface gives the same within 0.01):**

| AOT | W = 5 | W = 20 | W = 40 |
|---|---|---|---|
| 0.05 | 1.01 | 1.02 | 1.00 |
| 0.15 | 1.02 | 1.01 | 0.94 |
| 0.40 | 0.98 | 0.97 | 0.80 |

- Over all the cases, `representative`: median 1.00, p10-p90 0.83-1.05. mean_tau: median 1.04, p10-p90 0.98-1.16.
- The error is negative at large W and AOT (path term over-absorbed), the opposite sign of the AERONET excess.

**Reading:**

- The coupling of gasabs is right within a few percent in the 931-990 nm window, and does not explain the x1.2-1.3
  of `representative`, nor the slope 1.44 of p3_rep_nonneg.
- Candidates left, not tested:
  - 990-1060 nm, outside the SOS-ABS range and the ppld windows: the path term keeps the direct-beam transmittance
    there, which over-absorbs, so W would come out low, not high. A small effect (T > 0.98).
  - The EnMAP band centres and responses (Gaussian bands everywhere in sections 7-10). *Checked in section 11: not
    the cause.*
  - The AERONET TCWV itself.
  - The path reflectance of hGRS (aerosol model, `k R_path`) and the AOT retrieved before the water vapour.

**Limits:**

- SOS-ABS stops at 990 nm; the hGRS fit runs to 1060 nm.
- One aerosol model, one H2O profile, a rough surface at 5 m/s; the glint stays in R0 (glint angle > 30 deg).
- Synthetic spectra built with the gasabs absorption: the test checks the coupling, not the absorption model.
- The outputs (`check2_<model>.csv`) are not committed. The script rebuilds them in about 3 min per model.

## 11. EnMAP band responses in the water vapour fit (2026-12-28)

Section 10 leaves the band centres and responses among the candidates for the x1.2-1.3 of `representative`. This
section tests them, offline, on the station spectra.

**Bands of the fit:**

- The 931-1060 nm window holds SWIR bands only: 13 bands from 931.2 to 1059.4 nm, about 10 nm apart, FWHM 9.6-10.9 nm.
  The VNIR ramp and the VNIR/SWIR overlap (975-990 nm) do not enter the fit.
- hGRS uses Gaussian bands at the scene centre wavelength and FWHM of the metadata (H5).
- Smile: the L1C metadata gives a polynomial per band over the detector columns (`smileCorrection`, "applied=no").
  For the fit bands it ranges from -0.27 to +0.28 nm across the swath, the same for all of them (checked on
  products of 2022-2025).
- The nominal centres differ by 0.3 nm between products: first band at 931.2 nm (42 of the 60 matchups) or 931.5 nm
  (18), i.e. two spectral calibrations.

**Method:** `validation/gas_audit/wv_srf_test.py`: the fit of section 8 (60 matchups, path `c wl^-n` free,
non-negative surface), with the band responses changed in the transmittance model:

- a common shift of the band centres, -1 to +1 nm;
- the FWHM times 0.9 and 1.1;
- a shift fitted together with W (-2 to +2 nm).

**Sensitivity (representative):**

| bands | W / W(nominal) | TCWV / AERONET (median) |
|---|---|---|
| shift -1 nm | 0.78 | 0.88 |
| shift -0.5 nm | 0.87 | 1.02 |
| shift -0.25 nm | 0.94 | 1.16 |
| nominal | 1.00 | 1.27 |
| shift +0.25 nm | 1.06 | 1.37 |
| shift +0.5 nm | 1.13 | 1.42 |
| FWHM x 0.9 | 1.02 | 1.33 |
| FWHM x 1.1 | 0.97 | 1.19 |

mean_tau gives the same sensitivity (W / W(nominal) 0.79-1.26 for -1 to +1 nm).

**Shift fitted with W:**

| calibration (first band) | n | representative: shift (nm) | mean_tau: shift (nm) |
|---|---|---|---|
| 931.2 nm | 42 | +0.01 | -0.26 |
| 931.5 nm | 18 | -0.30 | -0.55 |
| all | 60 | -0.12 (p25 -0.37, p75 +0.16) | -0.29 |

- With the free shift, the TCWV ratio stays at 1.32 (representative), and the fit residual drops by only 3 %.
- RdP-EsNM and Lake_Okeechobee reach the bound (-2 nm): at the brightest sites the shift is not constrained.

**Reading:**

- W rises by about 6 % per +0.25 nm of shift. The smile (+-0.27 nm) gives at most about +-7 % in W from one edge of
  the swath to the other: an across-track spread, not a bias.
- Closing the x1.27 would need all the centres 0.5 nm below the metadata, twice the smile.
- The station spectra recover the calibration change: on the older products (931.5 nm) the fitted shift is -0.30 nm,
  the size of the update; on the current ones (931.2 nm) it is +0.01 nm. The current centres are right within about
  0.1 nm, so they do not explain the excess.
- With mean_tau, the current products need -0.26 nm; with representative they need none. The shift takes up part of
  the absorption-model error, and this is one more sign that the representative model is right (section 7).
- The FWHM matters less: +-10 % changes W by -3 to +2 %.
- Candidates left: the AERONET TCWV itself, and the path reflectance and AOT of hGRS retrieved before the water vapour.
  *Section 12: AERONET is 7 % below CAMS, which accounts for part of the excess; the rest is a trend with the column
  or the air mass.*

**Limits:**

- Gaussian responses: the metadata gives the centre and FWHM only, not the response shape.
- Offline fit with a free path shape, as in section 8.
- The two calibrations cover different sites, so their TCWV ratios (1.30 and 1.15) cannot be compared directly.
- The outputs (`srf_<model>.csv`) are not committed. The script rebuilds them in about 3 min per model.

## 12. TCWV against CAMS, and a critical look at the water vapour results (2026-12-28)

Sections 6-11 take AERONET-OC as the TCWV truth. This section adds a second reference, CAMS, and then looks
critically at what sections 6-12 can and cannot conclude.

**Method:** `validation/gas_audit/tcwv_cams.py`:

- CAMS TCWV from the forecast file of each matchup (0.4 deg, 3 h), nearest grid point and time, as hGRS reads it.
  Bilinear interpolation in space and linear in time agrees where it works (48 of the 61 matchups; ratio 1.000,
  RMSD 0.95 kg m-2). It fails on the daily files of 2025-2026.
- The 61 QC matchups of p2/p3, with AERONET-OC TCWV and the hGRS TCWV of p2_base, p2_h2o_rep, p3_nonneg and
  p3_rep_nonneg.
- Air mass 1/cos(SZA) + 1 (EnMAP views near nadir); Rrs(667) of AERONET-OC as turbidity indicator.

**AERONET against CAMS:** median ratio 0.93 (p25-p75 0.81-0.96), bias -2.5 kg m-2, RMSD 4.9 kg m-2, r 0.94,
slope 0.95. The ratio does not depend on the column (0.94, 0.89 and 0.94 below 15, at 15-25 and above 25 kg m-2).
Most sites are at 0.84-0.96; Kemigawa_Offshore, Lucinda and Venise at 0.99-1.01; MVCO lowest at 0.73.

**hGRS against both references (61 matchups):**

| version | / CAMS: median [p25, p75] | RMSD | r | slope | / AERONET: median | RMSD | r | slope |
|---|---|---|---|---|---|---|---|---|
| p2_base | 0.83 [0.68, 1.13] | 10.6 | 0.69 | 0.80 | 0.95 | 9.8 | 0.75 | 0.86 |
| p2_h2o_rep | 1.40 [1.00, 1.70] | 13.4 | 0.79 | 1.11 | 1.56 | 13.9 | 0.86 | 1.20 |
| p3_nonneg | 0.66 [0.47, 0.81] | 9.8 | 0.81 | 0.95 | 0.71 | 6.5 | 0.91 | 1.04 |
| p3_rep_nonneg | 1.02 [0.65, 1.34] | 10.9 | 0.86 | 1.35 | 1.17 | 10.1 | 0.94 | 1.44 |

**p3_rep_nonneg by CAMS column:**

| CAMS (kg m-2) | n | air mass | / CAMS | / AERONET | AERONET / CAMS |
|---|---|---|---|---|---|
| < 15 | 23 | 2.89 | 0.78 | 0.89 | 0.94 |
| 15-25 | 18 | 2.30 | 1.01 | 1.14 | 0.89 |
| >= 25 | 20 | 2.10 | 1.25 | 1.36 | 0.94 |

**What explains ln(p3_rep_nonneg / CAMS):**

| predictors | coefficients | R2 |
|---|---|---|
| ln W | +0.37 | 0.16 |
| air mass M | -0.54 | 0.17 |
| Rrs(667) | -34 sr | 0.17 |
| ln W + M | +0.20, -0.34 | 0.19 |
| ln W + M + Rrs(667) | +0.14, -0.26, -25 sr | 0.26 |

- ln W and M are correlated (r = -0.73): low columns come with a low Sun (winter, high latitude).
- Within sites the trend with ln W remains: +0.35 at AAOT (n 18, 6-38 kg m-2), +0.30 at Chesapeake_Bay (n 17, 5-53),
  but -0.06 at Bahia_Blanca (n 5) and +1.49 at MVCO (n 6).
- The slope of p3_rep_nonneg on CAMS is robust: 1.35 (OLS), 1.30 without the three single-matchup sites (Lucinda,
  Venise, Lake_Erie, the most extreme), 1.37 as the median of the pairwise slopes.

**Reading:**

- About 7 points of the x1.17 of p3_rep_nonneg against AERONET are the AERONET-CAMS offset. Against CAMS the median
  is 1.02.
- The remaining error is a trend, about x0.8 at low columns and x1.25 at high ones, seen against both references.
  Neither reference has such a trend against the other, so it comes from the hGRS retrieval.

**Critical look:**

1. **CAMS is not the truth either.** It is a forecast at 0.4 deg, and at coastal stations the grid cell mixes land and
   sea. AERONET and CAMS differ by 7 % with r 0.94, and nothing here says which one is right. AERONET is the
   measurement at the station, so it should stay the primary reference. CAMS mainly tells us that the AERONET scale
   is not obviously wrong by more than about 10 %, and that the trend is not in AERONET.
2. **"Right on average" is not a validation.** The median of 1.02 against CAMS is the balance of x0.78 and x1.25. By
   RMSD against CAMS, no variant beats the default: p2_base 10.6, p3_rep_nonneg 10.9, p3_nonneg 9.8 kg m-2. All the
   gains of p3 are in the correlation, not in the error.
3. **The trend may be an air-mass trend, not a column trend.** M explains as much as ln W, and the two cannot be
   separated with these 61 matchups (R2 0.16-0.19). The within-site trends do not settle it: at AAOT and Chesapeake
   Bay the column also follows the season, hence the Sun. Section 9 reads it as an error at large
   columns; that is not established.
4. **Most of the error is scatter, not bias.** The three predictors together explain 26 % of the variance. The hGRS
   RMSD (about 10 kg m-2) is twice the AERONET-CAMS RMSD (4.9 kg m-2). Precision matters more than the choice of
   H2O model for the TCWV product.
5. **The non-negative surface over-corrects at bright water.** The turbidity coefficient is now negative: RdP-EsNM
   0.57-0.59, Bahia_Blanca 0.67-0.89 against both references. The non-negative line removes the free slope that made
   the linear surface absorb (section 8), but it cannot follow a surface that really decreases with wavelength.
6. **The offline tests of sections 8 and 11 are proxies.** They use a free path shape and Gaussian bands; they gave
   x1.27 where hGRS gives x1.17 against AERONET. Section 8 also got the cause wrong at first (the ppld coefficients,
   corrected in section 10). Their conclusions on the surface term and the band centres hold in direction; their
   magnitudes should not be quoted as hGRS results.
7. **Small numbers.** Two sites (AAOT, Chesapeake_Bay) hold 35 of the 61 matchups, and four sites have one matchup
   each. The per-site ratios of sections 7-12 rest on 1-6 matchups outside these two.

**Decision:** the case for `h2o_model: representative` holds on physics (section 7: line by line) and on correlation
(r 0.94 against AERONET, 0.86 against CAMS). The case against switching the default now is the RMSD, which does not
improve, and the unexplained trend. Keep the defaults until the trend is understood.

**Next:**

- Separate the air mass from the column: synthetic retrievals at fixed W over SZA 20-70 with the hGRS fit (done:
  section 13; the air mass is not the cause, and the linear fit depends on its first guess), then the fixed-AOT
  rerun (AOT from AERONET) on the matchups.
- Report the TCWV against two references, with RMSD, in any later validation.

## 13. Air mass against column, and the first guess of the fit (2026-12-29)

Section 12 left the trend of the TCWV ratio open: it falls with the air mass and rises with the column, and the two
are correlated at the matchups (r = -0.73). This section separates them with synthetic retrievals, then tests a
weakness the synthetic runs showed: the dependence of the fit on its first guess.

### 13.1 Synthetic retrievals at fixed column

**Method:** `validation/gas_audit/wv_sza_test.py`.

- Truth, independent of the hGRS tables:
  - H2O absorption line by line (`h2o_lbl_tau.nc` of section 7), averaged in the cells of the gaseous LUT;
  - coupling: the ppld path model of gasabs applied to the line-by-line optical thickness at 0.005 cm-1
    (window H2O-940, 919.5-990 nm; direct beam beyond), the monochromatic assumption of the ppld fit, right within a
    few percent against SOS-ABS (section 10);
  - path reflectance of the hGRS TOA LUT (COAV_rh70, wind 2 m/s, VZA 5 deg, RAA 90 deg);
  - surface: dark water (flat 5e-4), or turbid, A / (a_w + c), with c = 100 m-1 (Bahia_Blanca, Chesapeake_Bay in the
    liquid-water fits of section 8) or 15 m-1 (RdP-EsNM), S(931 nm) = 0.005 or 0.015.
- Retrieval: the residual functions and `least_squares` options of `hgrs_kernel` (p3 code, b70f7c4), the hGRS
  tables of each `h2o_model`, the 13 EnMAP SWIR bands (Gaussian, centres and FWHM of the AAOT L1C), no noise, path
  shape exact (only its scale k fitted).
- Cases: SZA 20-70 deg (air mass 2.07-3.93), W 5-50 kg m-2, AOT 0.05 and 0.2: 336 per surface.

**Dark water, W retrieved / true (representative, non-negative surface; median of the two AOTs):**

| SZA (air mass) | W = 5 | W = 10 | W = 20 | W = 30 | W = 50 |
|---|---|---|---|---|---|
| 20 (2.07) | 1.10 | 1.08 | 1.06 | 1.04 | 1.00 |
| 40 (2.31) | 1.12 | 1.09 | 1.06 | 1.04 | 1.01 |
| 60 (3.00) | 1.06 | 1.03 | 1.02 | 1.00 | 0.96 |
| 70 (3.93) | 1.01 | 0.99 | 0.97 | 0.95 | 0.91 |

- mean_tau gives 0.63-0.82 over the same grid (section 7: 0.68 at W = 20).
- Both levels match the matchups: p3_nonneg 0.71 against AERONET; p3_rep_nonneg 1.17 against AERONET, 1.02 against
  CAMS.

**The two groups of section 12:** low column and low Sun (W 10, air mass 2.89) and high column and high Sun (W 30,
air mass 2.10), from a fit ln q = a + b ln W + c M per surface (bound hits at 60 kg m-2 left out):

| surface | b (ln W) | c (M) | q(W 10, M 2.89) | q(W 30, M 2.10) | high / low |
|---|---|---|---|---|---|
| dark | -0.04 | -0.05 | 1.05 | 1.04 | **0.99** |
| turbid, c 100, S 0.005 | +0.05 | -0.12 | 1.26 | 1.45 | 1.16 |
| turbid, c 100, S 0.015 | -0.03 | -0.20 | 1.54 | 1.74 | 1.12 |
| turbid, c 15, S 0.005 | +0.30 | +0.16 | 0.55 | 0.68 | 1.23 |
| observed (p3_rep_nonneg / CAMS) | | | 0.78 | 1.25 | **1.60** |

**Reading:**

- The air mass is not the cause. Over dark water the absorption, the coupling and the fit of hGRS give a ratio that
  falls by about 5 % per unit of air mass and slightly with the column: no trend between the two groups.
- The turbid surfaces give the observed direction (x1.12-1.23), but less than half of it in log terms, with levels
  from x0.55 to x1.74 depending on the assumed surface; the c = 15 case is low, as RdP-EsNM (0.57-0.59).
- The surface term, through the liquid-water dip the non-negative line cannot follow, is then the likeliest source
  of both the trend and the scatter. This gives liquid water more weight than section 8 did: on the station
  spectra, the liquid-water term did not beat the non-negative line, but the synthetic runs show the error that
  remains is of the size observed. The rest of the trend must come from scene properties that follow the season
  (turbidity, aerosol), which these runs cannot show.
- With the linear surface the synthetic retrievals were erratic (dark water 1.00-1.46), hit the 60 kg m-2 bound
  at turbid surfaces, and changed by up to x8 with the first guess. Hence 13.2.

### 13.2 First guess of the fit, on the station spectra

hGRS starts the fit from the CAMS column, `[W_CAMS, 1, 0, 0]` with the linear surface. Its options for the linear
surface are loose (`diff_step`, `xtol` and `ftol` 1e-2, `max_nfev` 40); the non-negative surface is fitted to
convergence (`gtol` 1e-15, `max_nfev` 200).

**Method:** `validation/gas_audit/wv_first_guess.py`, on the 61 QC matchups of section 12:

- the hGRS residuals and options on the station spectra (closure/*.nc);
- path reflectance of the TOA LUT with the closure aerosol mixture, the AERONET AOT and the station angles;
- first guess W0 = CAMS (as hGRS), 0.5 and 1.5 x CAMS, 10 and 40 kg m-2;
- a third variant, `tight`: the linear surface fitted with the options of the non-negative one.

This proxy is closer to hGRS than those of sections 8 and 11 (path term k R_path from the LUT): from CAMS it gives
1.00 (mean_tau, linear) against 0.95 for p2_base, 0.75 against 0.71 (p3_nonneg), 1.21 against 1.17
(p3_rep_nonneg). Representative with the linear surface is the exception: 1.33 against 1.56 (p2_h2o_rep).

**Change of W between the first guesses 0.5 and 1.5 x CAMS:**

| fit | median nfev | \|dW\| > 2 kg m-2 | median \|dW\| / W | first guess kept, p75 |
|---|---|---|---|---|
| linear, hGRS options, mean_tau | 7 | 32 of 61 | 0.09 | 0.31 |
| linear, hGRS options, representative | 6 | 23 of 61 | 0.08 | 0.16 |
| linear, tight, both models | 16-18 | 2 of 61 | 0.00 | 0.00 |
| non-negative, both models | 10-12 | 0-1 of 61 | 0.00 | 0.00 |

("first guess kept": (W(1.5) - W(0.5)) / W_CAMS, 1 if the fit returned its first guess.)

**W / AERONET by first guess, median, and RMSD to AERONET (kg m-2):**

| fit | CAMS | 0.5 CAMS | 1.5 CAMS | 10 | 40 |
|---|---|---|---|---|---|
| mean_tau, linear (p2_base) | 1.00 / 10.0 | 0.82 / 9.7 | 1.06 / 10.6 | 0.88 / 10.8 | 1.22 / 14.6 |
| mean_tau, linear tight | 1.00 / 12.2 | 0.96 / 12.1 | 1.01 / 12.6 | 0.97 / 12.2 | 1.13 / 15.4 |
| mean_tau, non-negative | 0.75 / 7.1 | same | same | same | same |
| representative, linear | 1.33 / 12.7 | 1.48 / 14.2 | 1.57 / 14.3 | 1.53 / 14.1 | 1.68 / 16.6 |
| representative, linear tight | 1.59 / 16.3 | 1.59 / 16.4 | 1.62 / 16.3 | 1.59 / 16.4 | 1.64 / 18.3 |
| representative, non-negative | 1.21 / 10.0 | same | same | same | same |

**Reading:**

- The linear fit of hGRS stops before it converges (6-7 evaluations) and keeps part of its first guess: in half of
  the matchups W moves by more than 2 kg m-2 between 0.5 and 1.5 x CAMS, and in a quarter it keeps 16-31 % of it.
  The cause is the tolerances: fitted to convergence, the same model gives one answer.
- Converged, the linear surface is worse: RMSD 12.2 instead of 10.0 (mean_tau) and 16.3 instead of 12.7
  (representative). Part of the skill of the default (p2_base) is the CAMS first guess, kept by the early stop: a
  hidden prior toward CAMS. This also weakens the comparison against CAMS of section 12 for p2_base. (In hGRS
  this is not confirmed: moving the first guess away from CAMS does not raise the RMSD, see 13.3.)
- The non-negative surface does not depend on the first guess, and it beats the converged linear surface for both
  models. Its result is the spectrum's.
- It is a numerical bug of the linear option (H15 below), independent of the H2O model. It does not change the
  decision of section 12. Offline, it also removes one argument for the default, its RMSD being in part borrowed
  from CAMS; 13.3 does not confirm that part in hGRS.

### 13.3 First guess of the fit, in hGRS (run h15)

**Method:** the p2_base configuration (mean_tau, linear surface) rerun on all the matchups with the CAMS first
guess of the water vapour fit scaled by 0.5 (`h15_fg05`) and 1.5 (`h15_fg15`). The scale is a new setting,
`water_vapor: first_guess_scale` (default 1.0, multiplies the CAMS column before the clip to [0.5, 59]), on the
local hGRS branch `feature/wv-first-guess-scale` (e2b64a2 = b70f7c4 + the setting); gasabs 0.4.1, pinned
worktrees. 103 products per version, the same 3 errors as p2_base and p3; the same 61 QC matchups as sections 9
and 12. Files: `hgrs_validation/README_h15.txt`, `compare_h15/`.

**TCWV against AERONET and CAMS (RMSD in kg m-2):**

| version | first guess | / AERONET, median [p25, p75] | RMSD to AERONET | slope | / CAMS, median | RMSD to CAMS |
|---|---|---|---|---|---|---|
| h15_fg05 | 0.5 x CAMS | 0.92 [0.71, 1.20] | 9.3 | 0.95 | 0.81 | 10.7 |
| p2_base | CAMS | 0.95 [0.76, 1.29] | 9.8 | 0.86 | 0.83 | 10.6 |
| h15_fg15 | 1.5 x CAMS | 1.03 [0.84, 1.41] | 9.4 | 0.82 | 0.96 | 9.2 |

(bias to AERONET -0.65, -0.71, +0.58 kg m-2; r 0.79, 0.75, 0.76.)

**Change of W between the first guesses 0.5 and 1.5 x CAMS, at the station:**

- median +1.24 kg m-2, median |dW| 1.45 kg m-2, median |dW| / W 0.08;
- |dW| > 2 kg m-2 in 22 of 61 matchups (offline proxy: 32 of 61), at most 35 kg m-2 (Chesapeake_Bay);
- first guess kept, (W(1.5) - W(0.5)) / W_CAMS: median 0.05, p75 0.20, p90 0.45 (offline: p75 0.31);
- against p2_base: h15_fg05 median -0.09 kg m-2 (16 matchups beyond 2), h15_fg15 +0.95 (24 beyond 2);
- per site, median dW: AAOT 1.67, Bahia_Blanca 3.63, Chesapeake_Bay 0.93, MVCO 0.79, RdP 1.18 kg m-2;
- matchup by matchup, dW in hGRS and in the offline proxy correlate weakly (r 0.19).

AOT550 is unchanged (RMSD 0.0526-0.0527); the Rrs RMSD stays within 9e-5 sr-1 of p2_base. The residual band
depth at 816.6 nm (the 820 nm water vapour band, outside the fit window) moves with the first guess: 4.1e-4,
5.1e-4 and 5.5e-4 sr-1 at the station for 0.5, 1 and 1.5 x CAMS.

**Reading:**

- H15 is confirmed in hGRS: the default result depends on an arbitrary starting point, by about +-5 % in the
  median ratio (0.92 to 1.03) and by more than 2 kg m-2 in a third of the matchups.
- It is somewhat smaller than offline (22 against 32 matchups beyond 2 kg m-2): the mega-pixel mean and the 5x5
  smoothing of hGRS likely damp it. The proxy gives its size, not which matchups it hits (r 0.19).
- The offline reading "the default's RMSD is in part borrowed from CAMS" does not hold in hGRS: moving the first
  guess away from CAMS, either way, gives an RMSD to AERONET of 9.3-9.4 against 9.8. Against CAMS, the 1.5 x
  version is even closer (9.2 against 10.6), so the closeness to CAMS of section 12 is not a prior inherited from
  the first guess either.
- The fix of H15 stays what it was; the RMSD gives no reason to keep the early stop.

### H15 - The linear water vapour fit stops before convergence and keeps part of the CAMS first guess [bug, MEDIUM]

`_fit_water_vapor_coupled_block` (`surface: linear`, the default): `diff_step`, `xtol` and `ftol` 1e-2,
`max_nfev` 40. On the station spectra the fit stops after 6-7 evaluations; W depends on the first guess (CAMS) by
9 % in the median and more than 2 kg m-2 in half of the matchups (13.2); in hGRS itself, the median ratio to
AERONET goes from 0.92 to 1.03 between 0.5 and 1.5 x CAMS, and W moves by more than 2 kg m-2 in 22 of 61
matchups, with no change in RMSD (13.3). Fix: fit to convergence, as the
non-negative surface, or make `non_negative` the default; the converged linear surface alone is worse (RMSD 12.2
against 10.0), so not without the non-negative surface.

**Limits:**

- Synthetic runs: no noise, path shape exact, one aerosol model, Gaussian bands, the ppld model as the true
  coupling, assumed turbid shapes; some turbid cases at W 40-50 hit the 60 kg m-2 bound.
- Station runs: station spectrum, not the mega-pixel mean of hGRS; AERONET AOT, not the first-guess AOT of hGRS; the
  other gases removed with fixed NO2 and CH4. The first-guess dependence is confirmed in hGRS (13.3).
- Run h15: only the linear surface with mean_tau, only two scales; the setting `first_guess_scale` is on a local
  branch, not in hGRS.
- The outputs (`wv_sza.csv`, `wv_first_guess.csv`) are not committed; the scripts rebuild them in a few minutes each.

**Next:**

- H15 confirmed in hGRS (13.3). Next: the fixed-AOT rerun (done: section 14; the AOT is not the cause of the
  trend).
- For the trend: a surface term with liquid-water absorption on top of the non-negative line, tested on the
  synthetic turbid cases first, then on the station spectra.

## 14. Fixed AOT: the water vapour fit with the AERONET AOT (2026-12-30)

The water vapour fit runs before the aerosol retrieval, so its path term (shape of `R_path`, coupling `T_atm(W)`)
is taken at the CAMS first-guess AOT, never at the retrieved one. The offline proxies of sections 8, 11 and 13 use
the AERONET AOT. This run gives hGRS the AERONET AOT, to tell whether the CAMS AOT explains the trend of section 12
(p3_rep_nonneg: slope 1.35 against CAMS, ratio falling with the air mass).

**Method:** a new setting `aerosol: first_guess_aod550_table` (validation only, default null, products unchanged):
a CSV (product, aod550) whose AOT550 replaces the CAMS first-guess AOT of the scenes it names. It sets the path
term and the coupling of the water vapour fit and the start of the aerosol fit; the AOT is still retrieved, and the
upper bound of the aerosol fit is raised to the AERONET value + 2 sigma of the CAMS prior where needed. Local hGRS
branch `feature/wv-first-guess-scale` (bc09471 = b70f7c4 + `first_guess_scale` + this setting), gasabs 0.4.1,
pinned worktrees. Table: AERONET AOT550 at the overpass (`aeronet_at_overpass.nc`), 105 products (one product with
two sites, 0.187 and 0.199, averaged). Versions:

- `fixaot_base`: p2_base (mean_tau, linear surface) with the table;
- `fixaot_rep_nonneg`: p3_rep_nonneg (representative, non-negative surface) with the table.

103 products per version, the same 3 errors as p2_base; the same 61 QC matchups. Files:
`hgrs_validation/README_fixaot.txt`, `compare_fixaot/`.

The AERONET AOT is close to CAMS in most matchups: AERONET - CAMS median -0.015 (p10 -0.108, p90 +0.046), more than
0.05 apart in 23 of 61.

**TCWV against AERONET and CAMS** (RMSD in kg m-2; slope: least squares of W against W_CAMS; last column:
correlation of ln(W / W_CAMS) with the two-way air mass):

| version | / AERONET, median [p25, p75] | RMSD to AERONET | / CAMS, median | RMSD to CAMS | slope | corr. with M |
|---|---|---|---|---|---|---|
| p2_base | 0.95 [0.76, 1.29] | 9.8 | 0.83 | 10.6 | 0.80 | +0.13 |
| fixaot_base | 1.02 [0.81, 1.32] | 9.3 | 0.86 | 10.3 | 0.80 | +0.19 |
| p3_rep_nonneg | 1.17 [0.89, 1.41] | 10.1 | 1.02 | 10.9 | 1.35 | -0.41 |
| fixaot_rep_nonneg | 1.20 [0.96, 1.54] | 10.8 | 1.10 | 11.1 | 1.37 | -0.42 |

**Change of W with the AERONET AOT, W(fixaot) - W(baseline):**

| configuration | median | median \|dW\| | \|dW\| > 2 kg m-2 | corr. with dAOT |
|---|---|---|---|---|
| mean_tau, linear | 0.00 | 1.19 | 20 of 61 | +0.23 |
| representative, non-negative | +0.11 | 0.39 | 13 of 61 | -0.63 |

Largest changes, representative + non-negative (W in kg m-2):

| site | first-guess AOT, CAMS -> AERONET | W, p3_rep_nonneg -> fixaot | AERONET |
|---|---|---|---|
| Banana_River | 0.37 -> 0.08 | 10.1 -> 24.7 | 15.9 |
| Lake_Erie | 0.14 -> 0.08 | 41.6 -> 52.6 | 23.5 |
| AAOT | 0.48 -> 0.34 | 39.2 -> 47.1 | 29.9 |
| South_Greenbay | 0.29 -> 0.39 | 27.5 -> 20.7 | 23.5 |

AOT550 RMSD 0.0526 -> 0.0537 (mean_tau), 0.0508 unchanged (representative). The Rrs RMSD changes by less than
1e-5 sr-1, except at 709 nm: 0.00160 -> 0.00138 (mean_tau), 0.00147 -> 0.00141 (representative).

**Reading:**

- The CAMS AOT is not the cause of the trend: with the AERONET AOT, p3_rep_nonneg keeps its slope (1.35 -> 1.37)
  and its correlation with the air mass (-0.41 -> -0.42). Together with section 13.1 (not the air mass in the
  absorption model), what is left is the surface term (13.1 turbid cases) and the path term itself.
- With the non-negative surface, W is little sensitive to the AOT in most matchups, but where the AOT changes much it
  follows it: a lower AOT gives a higher W (r -0.63). In the largest cases the AERONET AOT moves W away from
  AERONET (Banana_River, Lake_Erie, AAOT): a better AOT does not give a better W, and the RMSD rises from 10.1 to
  10.8. A lower AOT gives a path reflectance of another spectral shape (more Rayleigh-like), and with `path_slope:
  fixed` the fit can only scale it (k); the difference likely goes into W and the surface line. This points to the
  shape of the path term, not to the AOT value. Not tested: `path_slope: free` (hGRS option of the non-negative surface, k R_path wl^-dn) with the AERONET AOT.
- With the linear surface the median ratio moves from 0.95 to 1.02 and the RMSD drops from 9.8 to 9.3, but the
  changes are as large as those of the first-guess scaling (13.3: 22 of 61 beyond 2 kg m-2) and little tied to the
  AOT change (r +0.23). This is H15, the unconverged fit reacting to any change of its input, not a gain from the
  AOT; it is no argument for the linear surface.
- No default changed; the setting stays on a local branch, for validation.

**Limits:**

- The AERONET AOT is at 550 nm only: the aerosol model (CAMS-selected) and its spectral shape are unchanged.
- 35 of 61 matchups at two sites (AAOT 18, Chesapeake_Bay 17); the largest changes are at sites with 1-4
  matchups (Lake_Erie 1, Banana_River 4, South_Greenbay 2).
- The AOT is still retrieved after the water vapour fit: the Rrs and AOT columns show the effect of a different
  start of the aerosol fit and of the coupling factors, not of a fixed AOT.

**Next:**

- For the trend and the AOT sensitivity: the path term with `path_slope: free` (done: section 15; worse, the
  trend and the AOT sensitivity stay), and a surface term with liquid-water absorption on top of the non-negative
  line, on the synthetic turbid cases first, then on the station spectra.

## 15. Free spectral slope of the path term (2026-12-30)

Section 14 left a hypothesis: with the non-negative surface, W follows the first-guess AOT because the fit can only
scale the path reflectance (`k R_path`), not change its spectral shape. hGRS has an option for that,
`water_vapor: path_slope: free` (non-negative surface only): the path term becomes `k R_path lambda^-dn`, with
dn in `path_slope_limits` [-4, 4].

**Method:** p3_rep_nonneg (representative, non-negative surface) with `path_slope: free`, with the AERONET AOT of
section 14 (`fixaot_slope_rep_nonneg`) and, as a control, with the CAMS AOT (`slope_rep_nonneg`). Same code and
pins as section 14 (bc09471, gasabs 0.4.1). 103 products per version, the same 3 errors as p2_base. Four
`slope_rep_nonneg` matchups were killed at the 16 GB memory cap per product (kernel OOM, machine loaded) and rerun
at 24 GB; all four passed. The comparison has 62 QC matchups (one more at Thornton_C-power, not in the CAMS
table); the statistics below are on the 61 of sections 12-14. Files: `hgrs_validation/README_slope.txt`,
`compare_slope/`.

**TCWV against AERONET and CAMS** (all representative + non-negative; RMSD in kg m-2; slope: least squares of W
against W_CAMS; last column: correlation of ln(W / W_CAMS) with the two-way air mass):

| version | path slope | AOT | / AERONET, median [p25, p75] | RMSD to AERONET | RMSD to CAMS | slope | corr. with M |
|---|---|---|---|---|---|---|---|
| p3_rep_nonneg | fixed | CAMS | 1.17 [0.89, 1.41] | 10.1 | 10.9 | 1.35 | -0.41 |
| fixaot_rep_nonneg | fixed | AERONET | 1.20 [0.96, 1.54] | 10.8 | 11.1 | 1.37 | -0.42 |
| slope_rep_nonneg | free | CAMS | 1.30 [1.01, 1.61] | 12.9 | 13.0 | 1.41 | -0.39 |
| fixaot_slope_rep_nonneg | free | AERONET | 1.33 [1.12, 1.62] | 13.3 | 13.0 | 1.45 | -0.41 |

**Changes of W:**

| change | median | median \|dW\| | \|dW\| > 2 kg m-2 | corr. with dAOT |
|---|---|---|---|---|
| free slope, CAMS AOT | +1.08 | 1.58 | 24 of 61 | +0.09 |
| free slope, AERONET AOT | +0.70 | 1.06 | 25 of 61 | -0.09 |
| AERONET AOT, fixed slope (section 14) | +0.11 | 0.39 | 13 of 61 | -0.63 |
| AERONET AOT, free slope | 0.00 | 0.47 | 16 of 61 | -0.77 |

Median ratio to AERONET per site, fixed -> free slope (CAMS AOT): Chesapeake_Bay 1.23 -> 1.50 (17 matchups), MVCO
0.99 -> 1.41 (6), AAOT 1.30 -> 1.29 (18), RdP-EsNM 0.59 -> 0.87 (3), Bahia_Blanca 0.89 -> 0.99 (5). The largest
single changes are at Chesapeake_Bay, MVCO and AAOT, up to +28 kg m-2 (MVCO 23.2 -> 51.0, AERONET 17.7); one
Chesapeake_Bay matchup drops (20.0 -> 11.2, AERONET 7.5). AOT550 RMSD 0.0508-0.0509; the Rrs RMSD changes by less
than 1e-5 sr-1 (709 nm as in section 14).

**Reading:**

- The free slope makes W worse: higher in the median (1.17 -> 1.30 against AERONET) and with more scatter (RMSD
  10.1 -> 12.9). It helps where W was low (RdP-EsNM, Bahia_Blanca) and over-corrects the sites that were already
  close (MVCO).
- It does not remove the AOT sensitivity (r -0.77 against -0.63): the change of W with the AOT is not a missing
  power-law tilt of the path term. It does not remove the trend either (slope 1.41-1.45, corr. with M unchanged).
- Over 931-1060 nm, a tilt `lambda^-dn` of the path term and the surface line trade with the band depth: the extra
  degree of freedom goes into W. The section 14 hypothesis is not supported in this form; if the path term is the
  cause, it is not a spectral tilt.
- `path_slope: free` stays off (no default changed).

**Limits:**

- hGRS does not write the fitted dn (nor k and the surface line) in its outputs: whether dn reaches its bounds is not
  known. A diagnostic output of the water vapour fit parameters would be needed to go further.
- Same limits as section 14 (550 nm AOT only, 35 of 61 matchups at two sites).

**Next:**

- Write the water vapour fit parameters (k, dn, s0, s1) to a diagnostic output, to see what the fit does at the
  sites that move most.
- The surface term with liquid-water absorption on top of the non-negative line, on the synthetic turbid cases
  first (13.1), then on the station spectra.
