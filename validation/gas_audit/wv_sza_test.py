r'''Synthetic water vapour retrievals at fixed column over SZA 20-70 deg, with the hGRS fit (931-1060 nm), to separate
the air mass from the column in the trend of section 12 (TCWV / reference falls with the air mass and rises with W).
Section 13 of AUDIT_gas_transmittance.md.

Truth (independent of the hGRS tables):
  y = conv(T_atm,true Tother_atm R_path) + conv(T_w,true Tother_w S),  divided by conv(Tother_dir) as in hGRS
  - H2O absorption line by line (h2o_lbl_tau.nc of h2o_lbl_tau.py, HITRAN, section 7), averaged in the cells of the
    gaseous LUT;
  - coupling: the ppld path model of gasabs applied to the line-by-line optical thickness at 0.005 cm-1
    (T = <(1 + s2 eta M tau)^(-1/s2)>, eta and s2 of the window H2O-940, 919.5-990 nm; direct beam beyond 990 nm),
    i.e. the monochromatic assumption the ppld fit was made under (section 10: right within a few %);
  - R_path: TOA LUT of hGRS (COAV_rh70, wind 2 m/s), log-log interpolation 800-1000-1600 nm, VZA 5, RAA 90;
  - S: water-leaving term, dark (flat 5e-4) or turbid A / (a_w(wl) + c), c 100 or 15 m-1, S(931) 0.005 or 0.015.
Retrieval: hgrs.hgrs_kernel residuals and least_squares options of the p3 code (b70f7c4), coupled model,
surface linear or non_negative; tables of hGRS (LUTTables Twv 'dir' of the h2o_model, GasTransmittance 'atm'),
EnMAP SWIR bands (Gaussian, centres and FWHM of the AAOT 2022-06-23 L1C), noise-free; first guess FG x W true
(argv[5], default 1; hGRS starts from CAMS), k 1.

Usage, with the p3 pins (hGRS b70f7c4, gasabs 0.4.1) first on PYTHONPATH:
  python wv_sza_test.py <h2o_lbl_tau.nc> <toa_lut_opac_wind_up_v3.nc> <purewater_abs_coefficients_v3.dat> <out.csv> [FG]
'''
import sys, warnings
import numpy as np, pandas as pd, xarray as xr
from scipy.optimize import least_squares
import gasabs
from gasabs.transmittance import path_length_transmittance
from hgrs.gas_coupling import GasTransmittance
from hgrs.lut_tables import TWV_TCWV
from hgrs import hgrs_kernel as hk
warnings.filterwarnings('ignore')
LBL, TOA, AW, OUT = sys.argv[1:5]
FG = float(sys.argv[5]) if len(sys.argv) > 5 else 1.   # first guess W0 = FG x W true (hGRS: CAMS)

CEN = np.array([931.52, 941.54, 951.69, 961.96, 972.35, 982.86, 993.49, 1004.22, 1015.07, 1026.01, 1037.06,
                1048.2, 1059.43])
FWHM = np.array([9.58, 9.71, 9.83, 9.94, 10.06, 10.16, 10.27, 10.37, 10.48, 10.58, 10.68, 10.77, 10.86])
SZAS, VZA, RAA = [20, 30, 40, 50, 60, 70], 5., 90.
WS, AOTS = [5., 10., 15., 20., 30., 40., 50.], [0.05, 0.2]
P, OTHER = 1013., (0.0067, 2e-6, 0.0105)
MODEL_AER = 'COAV_rh70'

g = gasabs.open_gas_lut()
wl = g.wl.values
fine = (wl > CEN[0] - 3 * FWHM[0]) & (wl < CEN[-1] + 3 * FWHM[-1])
wlf = wl[fine]


def conv(v):
    out = []
    for c, f in zip(CEN, FWHM):
        w = np.exp(-0.5 * ((wlf - c) / (f / 2.3548)) ** 2)
        w[np.abs(wlf - c) > 3 * f] = 0
        out.append((v[..., fine] * w).sum(-1) / w.sum())
    return np.stack(out, -1)


# line-by-line optical thickness, cell index on the gaseous LUT grid
L = xr.open_dataset(LBL)
W0, lam, tau = L.attrs['W0_kg_m2'], 1e7 / L.nu.values, L.tau.values
edges = np.r_[wl[0] - (wl[1] - wl[0]) / 2, 0.5 * (wl[1:] + wl[:-1]), wl[-1] + (wl[-1] - wl[-2]) / 2]
cell = np.digitize(lam, edges) - 1
ok = fine[np.clip(cell, 0, len(wl) - 1)] & (cell >= 0) & (cell < len(wl))
cell, tau, lam = cell[ok], tau[ok], lam[ok]
cnt = np.bincount(cell, minlength=len(wl))
in_win = (lam >= 919.5) & (lam < 990.)


def cellmean(v):
    s = np.bincount(cell, weights=v, minlength=len(wl))
    return np.where(cnt > 0, s / np.maximum(cnt, 1), 1.)


gt_ref = GasTransmittance(g, 0.35, 'path_length', 'lbl_o2b', h2o_model='mean_tau')


def truth_h2o(term, M, W, aot):
    t = W / W0 * tau
    if term == 'dir':
        return cellmean(np.exp(-M * t))
    eta, s2 = gt_ref.eta_s2(term, 'H2O-940', M, aot, W / 10.)
    v = np.where(in_win, path_length_transmittance(eta * M * t, s2), np.exp(-M * t))
    return cellmean(v)


# path reflectance of the TOA LUT
lut = xr.open_dataset(TOA).isel(wind=1).sel(model=MODEL_AER)['I']
raa_lut = (180 - RAA) % 360


def path(sza, aot):
    I = lut.sel(wl=[0.8, 1.0, 1.6]).interp(vza=VZA, azi=raa_lut).interp(sza=sza).interp(aot_ref=aot).values
    R = I / np.cos(np.radians(sza))
    return np.exp(np.interp(np.log(wl / 1e3), np.log([0.8, 1.0, 1.6]), np.log(R)))


aw_t = pd.read_csv(AW, sep=r'\s+', comment='%')
aw = np.interp(wl, aw_t.wl.values, aw_t.a_coef.values)
i931 = np.argmin(abs(wl - CEN[0]))
turbid = lambda c, s931: s931 * (1. / (aw + c)) / (1. / (aw[i931] + c))
# c of the liquid-water fits of section 8 (wv_surface_test.py, median per site): 15 (RdP-EsNM), 100 (Bahia_Blanca,
# Chesapeake_Bay); S(931) 0.005 (water-leaving part of rho(1020) ~ 0.012-0.02 at the stations) and 0.015
SURF = {'dark': np.full(wl.size, 5e-4), 'c100_lo': turbid(100., 0.005), 'c100_hi': turbid(100., 0.015),
        'c15_lo': turbid(15., 0.005)}

models = {m: GasTransmittance(g, 0.35, 'path_length', 'lbl_o2b', h2o_model=m) for m in ('representative', 'mean_tau')}
wl_mic = CEN / 1e3
rows = []
for sza in SZAS:
    M = 1 / np.cos(np.radians(sza)) + 1 / np.cos(np.radians(VZA))
    for aot in AOTS:
        Rp = path(sza, aot)
        oth = {k: gt_ref.other_gases(k, M, P, *OTHER, aot, h2o=2.) for k in ('dir', 'atm', 'w')}
        tod = conv(oth['dir'])
        tabs = {}
        for name, gt in models.items():
            Tatm = conv(np.stack([gt.total('atm', M, P, *OTHER, w, aot) for w in TWV_TCWV])) / tod
            Twv = conv(gt.water_vapor_table('dir', M, TWV_TCWV).values)
            tabs[name] = (Twv, Tatm)
        path_b = conv(Rp)
        for W in WS:
            ta, tw = truth_h2o('atm', M, W, aot), truth_h2o('w', M, W, aot)
            for sname, S in SURF.items():
                y = (conv(ta * oth['atm'] * Rp) + conv(tw * oth['w'] * S)) / tod
                out = dict(sza=sza, M=M, aot=aot, W=W, surface=sname,
                           path_frac=float((conv(Rp) / (conv(Rp) + conv(S)))[:3].mean()))
                for name, (Twv, Tatm) in tabs.items():
                    for fit in ('linear', 'non_negative'):
                        if fit == 'non_negative':
                            res, x0 = hk._water_vapor_residuals_coupled_nonneg, [min(FG * W, 59.), 1., 1e-3, 1e-3]
                            opt = dict(bounds=([0, 0, 0, 0], [60, 5, 1, 1]), gtol=1e-15, max_nfev=200)
                        else:
                            res, x0 = hk._water_vapor_residuals_coupled, [min(FG * W, 59.), 1., 0., 1e-3]
                            opt = dict(bounds=([0, 0, -10, -1], [60, 5, 1, 1]), diff_step=1e-2, xtol=1e-2,
                                       ftol=1e-2, max_nfev=40)
                        r = least_squares(res, x0, args=(TWV_TCWV, Twv, Tatm, path_b, wl_mic, y), **opt)
                        tag = f'{name[:3]}_{fit[:3]}'
                        out[f'q_{tag}'] = r.x[0] / W
                        out[f'k_{tag}'] = r.x[1]
                        out[f'nfev_{tag}'] = r.nfev
                rows.append(out)
        print('sza', sza, 'aot', aot, flush=True)
t = pd.DataFrame(rows)
t.to_csv(OUT, index=False)
pd.set_option('display.width', 200)
for c in [c for c in t.columns if c.startswith('q_')]:
    print(f'\n{c}: W_ret / W_true, rows SZA (M), columns W; AOT 0.05 and 0.2 pooled (median)')
    for s in SURF:
        print(' ', s)
        print(t[t.surface == s].pivot_table(index='sza', columns='W', values=c, aggfunc='median').round(3).to_string())
