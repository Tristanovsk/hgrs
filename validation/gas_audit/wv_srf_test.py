r'''Sensitivity of the hGRS-like water vapour fit (931-1060 nm, EnMAP SWIR bands) to the band responses, on the
EnMAP TOA spectra of the stations (closure/*.nc), against AERONET-OC TCWV.
Model as wv_surface_test.py, non-negative surface (hGRS surface: non_negative), path c wl^-n free.
Band responses: Gaussian at the product centres and FWHM (as hGRS), then
  - common shift of the centres d = -1 .. +1 nm (smile of the SWIR fit bands: -0.27..+0.28 nm across track);
  - FWHM x 0.9 and x 1.1;
  - shift fitted with W (free, -2..+2 nm).
Section 11 of AUDIT_gas_transmittance.md. Usage, from this folder:
  PYTHONPATH=<hGRS checkout at b70f7c4> python wv_srf_test.py <representative|mean_tau> <output.csv>
The station spectra come from closure/ENMAP01*.nc of the AERONET-OC validation (validation/aeronet_oc/closure.py).
About 3 min per model.'''
import sys, warnings
import numpy as np, pandas as pd, xarray as xr
from scipy.optimize import least_squares
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aeronet_oc'))
MODEL, OUT = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[:1]   # wv_experiments reads sys.argv at import
from hgrs.gas_coupling import GasTransmittance
from wv_experiments import bands, W_GRID, GAS_LUT
from closure_stats import load
warnings.filterwarnings('ignore')
RANGE = (931., 1060.)
SHIFTS = np.arange(-2., 2.01, 0.25)
ds = load()
gt = GasTransmittance(xr.open_dataset(GAS_LUT), 0.35, 'path_length', 'lbl_o2b', h2o_model=MODEL)
fine = (gt.wl > 880) & (gt.wl < 1120)
wl_f = gt.wl[fine]
rows = []
for i in range(ds.sizes['matchup']):
    d = ds.isel(matchup=i)
    wl, fw, r = d.wl_band.values, d.fwhm.values, d.Rtoa_enmap.values
    j865 = np.argmin(abs(wl - 865))
    if not np.isfinite(d.tcwv) or float(d.Rtoa_enmap_std[j865] / r[j865]) > 0.15:
        continue
    M = 1 / np.cos(np.radians(float(d.sza))) + 1 / np.cos(np.radians(float(d.vza)))
    aot = float(d.aot550)
    P = float(d.pressure) if np.isfinite(d.pressure) else 1013.
    args = (M, P, 0.0067, 2e-6, 0.0105)
    idx = np.flatnonzero((wl >= RANGE[0]) & (wl <= RANGE[1]) & np.isfinite(r))
    wl_b, fw_b = wl[idx], fw[idx]
    oth = gt.other_gases('dir', *args)[fine]
    f_tab = {k: np.stack([gt.total(k, *args, w, aot)[fine] for w in W_GRID]) / oth for k in ('atm', 'w')}
    t_other = bands(wl_f, oth, wl_b, fw_b)
    y = r[idx] / t_other
    x = wl_b / 1000
    conv = lambda sh, sc: {k: bands(wl_f, f_tab[k], wl_b + sh, fw_b * sc) for k in f_tab}
    tabs = {sh: conv(sh, 1.) for sh in SHIFTS}

    def T(k, W, sh=0., sc=None, tab=None):
        if tab is None:
            j = np.clip(np.searchsorted(SHIFTS, sh) - 1, 0, len(SHIFTS) - 2)
            u = (sh - SHIFTS[j]) / (SHIFTS[j + 1] - SHIFTS[j])
            a, b = tabs[SHIFTS[j]][k], tabs[SHIFTS[j + 1]][k]
            tt = (1 - u) * a + u * b
        else:
            tt = tab[k]
        return np.array([np.interp(W, W_GRID, tt[:, n]) for n in range(len(idx))])

    path = lambda p: p[1] * x ** -p[2]
    surf = lambda p: p[3] + (p[4] - p[3]) * (x - x[0]) / (x[-1] - x[0])
    p0, lo, hi = [20, float(y.min()), 1., 0., 0.], [0, 0, -4, 0, 0], [60, 1, 8, 1, 1]
    out = dict(site=str(d.site.values), W_aer=float(d.tcwv), aot=aot, rho865=float(r[j865]), c931=wl_b[0])

    def fit(tab=None, sh=0.):
        f = lambda p: T('atm', p[0], sh, tab=tab) * path(p) + T('w', p[0], sh, tab=tab) * surf(p) - y
        res = least_squares(f, p0, bounds=(lo, hi))
        return res.x[0], float(np.sqrt(np.mean(res.fun ** 2)))

    for sh in (-1., -0.5, -0.25, 0., 0.25, 0.5, 1.):
        out[f'W_s{sh:+.2f}'], out[f'rms_s{sh:+.2f}'] = fit(sh=sh)
    for sc in (0.9, 1.1):
        out[f'W_f{sc}'], out[f'rms_f{sc}'] = fit(tab=conv(0., sc))
    f = lambda p: T('atm', p[0], p[5]) * path(p) + T('w', p[0], p[5]) * surf(p) - y
    res = least_squares(f, [*p0, 0.], bounds=([*lo, -2], [*hi, 2]))
    out['W_free'], out['shift_free'], out['rms_free'] = res.x[0], res.x[5], float(np.sqrt(np.mean(res.fun ** 2)))
    rows.append(out)
    print(i, out['site'], round(out['W_aer'], 1), round(out['W_s+0.00'], 1), round(out['W_free'], 1), round(out['shift_free'], 2), flush=True)
t = pd.DataFrame(rows)
t.to_csv(OUT, index=False)
print(f'h2o_model {MODEL}, N = {len(t)}')
for c in [c for c in t.columns if c.startswith('W_') and c != 'W_aer']:
    q = t[c] / t.W_aer
    rc = c.replace('W_', 'rms_')
    print(f'  {c:9s} ratio median {q.median():.3f} [p25 {q.quantile(.25):.2f}, p75 {q.quantile(.75):.2f}]  '
          f'r {np.corrcoef(t[c], t.W_aer)[0, 1]:.2f}  W/W(0) median {(t[c] / t["W_s+0.00"]).median():.3f}  '
          f'fit rms {t[rc].median():.2e}')
print('free shift: median %.2f nm, p25 %.2f, p75 %.2f' % (t.shift_free.median(), t.shift_free.quantile(.25), t.shift_free.quantile(.75)))
print(t.groupby('site').agg(n=('W_aer', 'size'), shift=('shift_free', 'median'),
      q0=('W_s+0.00', lambda v: np.nan), ).drop(columns='q0').join(
      (t.assign(q0=t['W_s+0.00'] / t.W_aer, qf=t.W_free / t.W_aer).groupby('site')[['q0', 'qf']].median())).round(2).to_string())
