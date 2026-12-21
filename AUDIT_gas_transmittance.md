# Audit: gaseous absorption correction in hGRS (EnMAP, PRISMA) (2026-12-21)

Code: hGRS `develop` 2.2.1, 7f7ea80, read in a detached worktree at that commit. Gas physics comes from gasabs 0.4.1
(403a717, editable checkout `vrtc/gasabs`, branch main). This is a study note: read-only, nothing committed, no image
processed.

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
- The ppld coefficients were fitted with mean tau (`terms.py:72`): check the windows again against SOS-ABS after the
  switch.
- Validate the TCWV against AERONET with both models.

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

- EnMAP: -0.11 to +0.27 nm across the swath at O2-A (closure note), i.e. +-1-3 % at 760-765 nm.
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
- No end-to-end run, so the Rrs impacts above are estimates. The AOT response to H1/H3 needs a sensitivity run on a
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
