r'''Water vapour fit over 931-1060 nm (hGRS window) on the EnMAP TOA spectra of the stations (closure/*.nc), with
three surface terms, against AERONET-OC TCWV. Model: T_atm(W) c wl^-n + T_w(W) s(wl), data / T_dir(other gases),
transmittances of hgrs GasTransmittance (h2o_model from argv[1]) convolved with Gaussian bands (FWHM of the product).

  linear : s = a wl + b                                    (hGRS)
  water  : s = A / (a_w(wl) + c),        A, c >= 0         (turbid NIR: Rrs ~ bb / a, bb flat over 930-1060)
  water_g: s = g + A / (a_w(wl) + c),    g, A, c >= 0      (+ spectrally flat glint / foam)
  flat   : s = b,                b >= 0
  lin_nonneg: s = line between s(wl_first) >= 0 and s(wl_last) >= 0   (hGRS ``water_vapor: surface: non_negative``)
a_w: pure water, Roettgers et al. (Waterradiance, 20 C), averaged in the bands like the transmittances.
Path reflectance c wl^-n with c and n free (n in [-4, 8]), not the k R_path of hGRS.

Usage (section 8 of AUDIT_gas_transmittance.md), from this folder:
  PYTHONPATH=<hGRS checkout at b70f7c4> python wv_surface_test.py <representative|mean_tau> <purewater_abs_coefficients_v3.dat>
The station spectra come from closure/ENMAP01*.nc of the AERONET-OC validation (validation/aeronet_oc/closure.py).
Writes wv_surface_<model>.csv in the current folder.'''
import sys, warnings
import numpy as np, pandas as pd, xarray as xr
from scipy.optimize import least_squares
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aeronet_oc'))
from hgrs.gas_coupling import GasTransmittance
from wv_experiments import bands, W_GRID, GAS_LUT
from closure_stats import load
warnings.filterwarnings('ignore')
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'representative'
RANGE = (931., 1060.)
aw_tab = pd.read_csv(sys.argv[2], sep=r'\s+', comment='%')
ds = load()
g = xr.open_dataset(GAS_LUT)
gt = GasTransmittance(g, 0.35, 'path_length', 'lbl_o2b', h2o_model=MODEL)
aw_f = np.interp(gt.wl, aw_tab.wl.values, aw_tab.a_coef.values)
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
    t_other = bands(gt.wl, gt.other_gases('dir', *args), wl_b, fw_b)
    tab = {k: bands(gt.wl, np.stack([gt.total(k, *args, w, aot) for w in W_GRID]), wl_b, fw_b) / t_other
           for k in ('atm', 'w')}
    y = r[idx] / t_other
    x = wl_b / 1000
    T = lambda k, W: np.array([np.interp(W, W_GRID, tab[k][:, j]) for j in range(len(idx))])
    water = lambda c: bands(gt.wl, 1. / (aw_f + c), wl_b, fw_b)
    path = lambda p: p[1] * x ** -p[2]
    out = dict(site=str(d.site.values), W_aer=float(d.tcwv), aot=aot,
               rho865=float(r[j865]), rho1020=float(r[np.argmin(abs(wl - 1020))]))
    p0 = [20, float(y.min()), 1.]
    fits = {
        'linear': (lambda p: T('atm', p[0]) * path(p) + T('w', p[0]) * (p[3] * x + p[4]) - y,
                   [*p0, 0., 0.], ([0, 0, -4, -1, -1], [60, 1, 8, 1, 1])),
        'flat': (lambda p: T('atm', p[0]) * path(p) + T('w', p[0]) * p[3] - y,
                 [*p0, 0.], ([0, 0, -4, 0], [60, 1, 8, 1])),
        'lin_nonneg': (lambda p: T('atm', p[0]) * path(p) + T('w', p[0]) * (p[3] + (p[4] - p[3]) * (x - x[0]) / (x[-1] - x[0])) - y,
                       [*p0, 0., 0.], ([0, 0, -4, 0, 0], [60, 1, 8, 1, 1])),
        'water': (lambda p: T('atm', p[0]) * path(p) + T('w', p[0]) * p[3] * water(p[4]) - y,
                  [*p0, 0.01, 5.], ([0, 0, -4, 0, 0], [60, 1, 8, 10, 500])),
        'water_g': (lambda p: T('atm', p[0]) * path(p) + T('w', p[0]) * (p[5] + p[3] * water(p[4])) - y,
                    [*p0, 0.01, 5., 0.], ([0, 0, -4, 0, 0, 0], [60, 1, 8, 10, 500, 1])),
    }
    for name, (f, p, b) in fits.items():
        res = least_squares(f, p, bounds=b)
        out[name] = res.x[0]
        out[name + '_rms'] = float(np.sqrt(np.mean(res.fun ** 2)))
        if name == 'water':
            out['water_c'] = res.x[4]
    rows.append(out)
t = pd.DataFrame(rows)
t.to_csv(f'wv_surface_{MODEL}.csv', index=False)
print(f'h2o_model {MODEL}, fit {RANGE} nm, N = {len(t)}')
for k in ('linear', 'lin_nonneg', 'flat', 'water', 'water_g'):
    q = t[k] / t.W_aer
    print(f'  {k:8s} ratio median {q.median():.2f} [p25 {q.quantile(.25):.2f}, p75 {q.quantile(.75):.2f}]  '
          f'rmsd {np.sqrt(np.mean((t[k] - t.W_aer) ** 2)):.1f} kg m-2  r {np.corrcoef(t[k], t.W_aer)[0, 1]:.2f}  '
          f'fit rms {t[k + "_rms"].median():.1e}  corr(ratio, rho865) {np.corrcoef(q, t.rho865)[0, 1]:.2f}')
s = t.assign(**{k: t[k] / t.W_aer for k in ('linear', 'lin_nonneg', 'flat', 'water', 'water_g')}).groupby('site').agg(
    n=('W_aer', 'size'), rho865=('rho865', 'median'), linear=('linear', 'median'), lin_nn=('lin_nonneg', 'median'), flat=('flat', 'median'), water=('water', 'median'),
    water_g=('water_g', 'median'), c=('water_c', 'median'))
print(s.sort_values('rho865').round(3).to_string())
