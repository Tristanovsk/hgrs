r'''Dependence of the hGRS water vapour fit on its first guess, on the EnMAP station spectra (closure/*.nc of the
AERONET-OC validation), section 13 of AUDIT_gas_transmittance.md.

Per matchup of the 61 QC matchups of section 12 (tcwv_cams.csv of tcwv_cams.py): the hGRS coupled fit over 931-1060 nm,
residuals and least_squares options of hgrs.hgrs_kernel (p3 code, b70f7c4), linear surface (first guess
[W0, 1, 0, 0] as WaterVapor.solve) or non_negative, h2o_model representative or mean_tau, started from
W0 = CAMS (as hGRS), 0.5 x CAMS, 1.5 x CAMS, 10 and 40 kg m-2; 'tight': the linear surface fitted to
convergence (gtol 1e-15, max_nfev 200, the options of non_negative) instead of the hGRS options (diff_step, xtol and
ftol 1e-2, max_nfev 40).
Offline proxy of hGRS: station spectrum (not the mega-pixel), data divided by the direct-beam transmittance of the
other gases, path reflectance of the TOA LUT (models weighted by the closure aerosol_combination, AERONET AOT at
550 nm, station angles), Gaussian bands of the product.

Usage, with the p3 pins (hGRS b70f7c4, gasabs 0.4.1) first on PYTHONPATH:
  python wv_first_guess.py <closure folder> <tcwv_cams.csv> <toa_lut_opac_wind_up_v3.nc> <out.csv>
'''
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from scipy.optimize import least_squares
import gasabs
from hgrs.gas_coupling import GasTransmittance
from hgrs.lut_tables import TWV_TCWV
from hgrs import hgrs_kernel as hk
warnings.filterwarnings('ignore')
CLOSURE, CAMS, TOA, OUT = sys.argv[1:5]
RANGE, OTHER = (931., 1060.), (2e-6, 0.0105)

g = gasabs.open_gas_lut()
wl = g.wl.values
models = {m: GasTransmittance(g, 0.35, 'path_length', 'lbl_o2b', h2o_model=m) for m in ('representative', 'mean_tau')}
lut = xr.open_dataset(TOA).isel(wind=1)['I'].sel(wl=[0.8, 1.0, 1.6])


def conv(v, cen, fw):
    out = []
    for c, f in zip(cen, fw):
        w = np.exp(-0.5 * ((wl - c) / (f / 2.3548)) ** 2)
        w[np.abs(wl - c) > 3 * f] = 0
        out.append((v * w).sum(-1) / w.sum())
    return np.stack(out, -1)


def path(d):
    sza, vza, raa = float(d.sza), float(d.vza), float(d.raa)
    w = d.aerosol_combination.values
    I = lut.sel(model=d.model.values).interp(vza=vza, azi=(180 - raa) % 360).interp(sza=sza)
    I = I.interp(aot_ref=float(d.aot550)).values               # (model, wl)
    R = (w[:, None] * I).sum(0) / w.sum() / np.cos(np.radians(sza))
    return np.exp(np.interp(np.log(wl / 1e3), np.log([0.8, 1.0, 1.6]), np.log(R)))


cams = pd.read_csv(CAMS)
rows = []
for _, m in cams.iterrows():
    d = xr.open_dataset(Path(CLOSURE) / f'{m.matchup}.nc').load()
    cen, fw, r = d.wl.values, d.fwhm.values, d.Rtoa_enmap.values
    k = (cen >= RANGE[0]) & (cen <= RANGE[1]) & np.isfinite(r)
    cen, fw, r = cen[k], fw[k], r[k]
    M = 1 / np.cos(np.radians(float(d.sza))) + 1 / np.cos(np.radians(float(d.vza)))
    P, aot = float(d.pressure) if np.isfinite(d.pressure) else 1013., float(d.aot550)
    args = (M, P, float(d.tco3), *OTHER)
    Rp = conv(path(d), cen, fw)
    out = dict(matchup=m.matchup, site=m.site, W_aer=m.tcwv_aer, W_cams=m.cams, M=M)
    for name, gt in models.items():
        tod = conv(gt.other_gases('dir', *args), cen, fw)
        Tatm = conv(np.stack([gt.total('atm', *args, w, aot) for w in TWV_TCWV]), cen, fw) / tod
        Twv = conv(gt.water_vapor_table('dir', M, TWV_TCWV).values, cen, fw)
        y, x = r / tod, cen / 1e3
        for fgname, w0 in (('cams', m.cams), ('half', 0.5 * m.cams), ('x1.5', 1.5 * m.cams), ('10', 10.), ('40', 40.)):
            w0 = min(max(w0, 0.5), 59.)
            for fit in ('linear', 'tight', 'non_negative'):
                if fit == 'linear':
                    res, x0 = hk._water_vapor_residuals_coupled, [w0, 1., 0., 0.]
                    opt = dict(bounds=([0, 0, -10, -1], [60, 5, 1, 1]), diff_step=1e-2, xtol=1e-2, ftol=1e-2,
                               max_nfev=40)
                elif fit == 'tight':
                    res, x0 = hk._water_vapor_residuals_coupled, [w0, 1., 0., 0.]
                    opt = dict(bounds=([0, 0, -10, -1], [60, 5, 1, 1]), gtol=1e-15, max_nfev=200)
                else:
                    res, x0 = hk._water_vapor_residuals_coupled_nonneg, [w0, 1., 1e-3, 1e-3]
                    opt = dict(bounds=([0, 0, 0, 0], [60, 5, 1, 1]), gtol=1e-15, max_nfev=200)
                f = least_squares(res, x0, args=(TWV_TCWV, Twv, Tatm, Rp, x, y), **opt)
                tag = f'{name[:3]}_{fit[:3]}_{fgname}'
                out[f'W_{tag}'], out[f'nfev_{tag}'] = f.x[0], f.nfev
                out[f'rms_{tag}'] = float(np.sqrt(np.mean(f.fun ** 2)))
    rows.append(out)
    print(len(rows), m.site, flush=True)
t = pd.DataFrame(rows)
t.to_csv(OUT, index=False)
for n in ('rep_lin', 'rep_tig', 'rep_non', 'mea_lin', 'mea_tig', 'mea_non'):
    dw = t[f'W_{n}_x1.5'] - t[f'W_{n}_half']
    print(f'{n}: W(1.5 CAMS) - W(0.5 CAMS) median {dw.median():+.2f}, |.| > 2 kg m-2 in {int((dw.abs() > 2).sum())}'
          f' of {len(t)}, median |.| / W {(dw / t[f"W_{n}_cams"]).abs().median():.2f}, '
          f'fraction of the first guess kept, p75 {(dw / t.W_cams).quantile(.75):.2f}')
FG = ('cams', 'half', 'x1.5', '10', '40')
for name in ('rep', 'mea'):
    for fit in ('lin', 'tig', 'non'):
        print(f'\n{name}_{fit}: by first guess, W / AERONET median [p25, p75], RMSD to AERONET and CAMS, '
              f'r(W, first guess), median nfev, median |W - W(cams)|')
        base = t[f'W_{name}_{fit}_cams']
        for fg in FG:
            W = t[f'W_{name}_{fit}_{fg}']
            q = W / t.W_aer
            w0 = {'cams': t.W_cams, 'half': .5 * t.W_cams, 'x1.5': 1.5 * t.W_cams}.get(fg)
            r0 = np.corrcoef(W, w0)[0, 1] if w0 is not None else np.nan
            print(f'  {fg:5s} {q.median():.2f} [{q.quantile(.25):.2f}, {q.quantile(.75):.2f}]  '
                  f'rmsd {np.sqrt(np.mean((W - t.W_aer) ** 2)):5.1f} / {np.sqrt(np.mean((W - t.W_cams) ** 2)):5.1f}  '
                  f'r0 {r0:5.2f}  nfev {t[f"nfev_{name}_{fit}_{fg}"].median():4.0f}  '
                  f'|dW| {np.median(abs(W - base)):5.2f}  rms {t[f"rms_{name}_{fit}_{fg}"].median():.1e}')
