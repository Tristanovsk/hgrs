r'''Check of the coupled water-vapour transmittances of gasabs (TermTransmittance, ppld table, h2o_model
representative / mean_tau) against the SOS-ABS coupled simulations (radcalnet_oc set v2, CKD 5 cm-1), 931-990 nm
(end of the simulated range).

Per EnMAP-like Gaussian band (FWHM 8 nm, centres 935-970 nm, truncated at 890-990 nm), coupling factor of a term
  F_X = ln T_X / ln T_dir
  SOS-ABS: T_atm = conv(R0_abs) / conv(R0_noabs) (path reflectance, albedo 0), T_w = conv(dR_abs) / conv(dR_noabs)
  (dR = R(albedo) - R0, surface term), T_dir = conv(Tg(m)) (CKD direct beam);
  gasabs: conv(T_X) / conv(T_dir) at the same W, air mass and AOT.
The absorption models differ (CKD vs REPTRAN), so the coupling is compared through F only. TCWV error of the
coupling: synthetic band spectra y = Tdir_g(W)^F_atm_SOS R0_noabs + Tdir_g(W)^F_w_SOS dR_noabs (gasabs absorption,
SOS-ABS coupling), fitted with the gasabs coupled model y = T_atm(W) k R0_noabs + T_w(W) s(wl), k free, s linear
or non-negative: W_ret / W_true = 1 if the gasabs coupling is right.
Cases: H2O 5, 20, 40 kg m-2, SZA 20-70, AOT 0.05-0.4, VZA 5/15/30 x azimuth 90/180, albedo 0.03 and 0.1.
Section 10 of AUDIT_gas_transmittance.md. Usage, with hGRS b70f7c4 and gasabs 0.4.1 on PYTHONPATH and the SOS-ABS
set in $SOS_ABS_DATA/v2 (default /data/sos_abs_coupling/v2, see radcalnet_oc scripts/sos_abs_coupling/coupling.py):
  python ppld_sos_check.py <representative|mean_tau> <output.csv> <radcalnet_oc>/scripts/sos_abs_coupling
About 3 min per model.'''
import sys, warnings
import numpy as np, pandas as pd, xarray as xr
from scipy.optimize import least_squares
sys.path.insert(0, sys.argv[3])
import coupling as cp
import gasabs
from hgrs.gas_coupling import GasTransmittance
warnings.filterwarnings('ignore')
MODEL, OUT = sys.argv[1], sys.argv[2]
LO, HI = 890., 990.
CENTRES, FWHM = np.arange(935., 971., 5.), 8.
W_GRID = np.array([0, 1, 2, 3.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 35, 40, 45, 50, 60.])


def bands(wl, v):
    out = []
    for c in CENTRES:
        w = np.exp(-0.5 * ((wl - c) / (FWHM / 2.3548)) ** 2) * ((wl >= LO) & (wl <= HI))
        w[np.abs(wl - c) > 2 * FWHM] = 0
        out.append((v * w).sum(-1) / w.sum())
    return np.stack(out, -1)


lut = cp.load(cp.DATA_V2)
ab, na, tg = lut['abs'], lut['noabs'], lut['tg']
wl_s = ab.wl.values * 1e3 if ab.wl.values.max() < 10 else ab.wl.values
sel_s = (wl_s >= LO) & (wl_s <= HI)
gt = GasTransmittance(gasabs.open_gas_lut(), 0.35, 'path_length', 'lbl_o2b', h2o_model=MODEL)
wl_g = gt.wl
sel_g = (wl_g >= LO - 1) & (wl_g <= HI + 1)
P, OTHER = 1013., (0.0067, 2e-6, 0.0105)
x = (CENTRES - CENTRES[0]) / (CENTRES[-1] - CENTRES[0])

vzas = [ab.vza.values[np.argmin(abs(ab.vza.values - v))] for v in (5, 15, 30)]
rows, cache = [], {}
for sza in ab.sza.values:
    mu0 = np.cos(np.radians(sza))
    for vza in vzas:
        M = 1 / mu0 + 1 / np.cos(np.radians(vza))
        for azi in (90., 180.):
            g = cp.geometry(na.sel(sza=sza, vza=vza, azi=azi))
            if not bool(g.valid):
                continue
            tgm = cp.tg_of_m(tg, M)
            for aot in ab.aot_ref.values:
                key = (round(M, 4), aot)
                if key not in cache:
                    cache[key] = {k: bands(wl_g[sel_g], np.stack([gt.total(k, M, P, *OTHER, w, aot)[sel_g]
                                                                  for w in W_GRID])) for k in ('atm', 'w', 'dir')}
                tab = cache[key]
                T = lambda k, W: np.array([np.interp(W, W_GRID, tab[k][:, j]) for j in range(len(CENTRES))])
                n_ = na.sel(sza=sza, vza=vza, azi=azi, aot_ref=aot)
                R0n = bands(wl_s[sel_s], (n_.I_up.sel(albedo=0) / mu0).values[sel_s])
                for h2o in ab.h2o.values:
                    W = h2o * 10
                    a_ = ab.sel(sza=sza, vza=vza, azi=azi, aot_ref=aot, h2o=h2o)
                    R0a = bands(wl_s[sel_s], (a_.I_up.sel(albedo=0) / mu0).values[sel_s])
                    lTd = np.log(bands(wl_s[sel_s], tgm.sel(h2o=h2o).values[sel_s]))
                    F_atm = np.log(R0a / R0n) / lTd
                    lTg = np.log(T('dir', W))
                    G_atm, G_w = np.log(T('atm', W)) / lTg, np.log(T('w', W)) / lTg
                    for alb in (0.03, 0.1):
                        dRn = bands(wl_s[sel_s], ((n_.I_up.sel(albedo=alb) - n_.I_up.sel(albedo=0)) / mu0).values[sel_s])
                        dRa = bands(wl_s[sel_s], ((a_.I_up.sel(albedo=alb) - a_.I_up.sel(albedo=0)) / mu0).values[sel_s])
                        F_w = np.log(dRa / dRn) / lTd
                        y = np.exp(F_atm * lTg) * R0n + np.exp(F_w * lTg) * dRn
                        out = dict(sza=sza, vza=round(float(vza), 1), azi=azi, aot=aot, W=W, albedo=alb, M=M,
                                   F_atm_sos=F_atm.mean(), F_atm_g=G_atm.mean(), F_w_sos=F_w.mean(), F_w_g=G_w.mean(),
                                   path_frac=float((R0n / (R0n + dRn)).mean()))
                        for surf in ('linear', 'nonneg'):
                            if surf == 'linear':
                                f = lambda p: T('atm', p[0]) * p[1] * R0n + T('w', p[0]) * (p[2] + p[3] * x) - y
                                b = ([0, 0.5, -1, -1], [60, 1.5, 1, 1])
                            else:
                                f = lambda p: T('atm', p[0]) * p[1] * R0n + T('w', p[0]) * (p[2] + (p[3] - p[2]) * x) - y
                                b = ([0, 0.5, 0, 0], [60, 1.5, 1, 1])
                            r = least_squares(f, [W, 1, dRn.mean(), dRn.mean()], bounds=b, x_scale=[10, 0.1, 0.01, 0.01])
                            out[f'W_{surf}'] = r.x[0]
                            out[f'k_{surf}'] = r.x[1]
                            out[f'rms_{surf}'] = float(np.sqrt(np.mean(r.fun ** 2)))
                        rows.append(out)
    print('sza', sza, len(rows), flush=True)
t = pd.DataFrame(rows)
for s in ('linear', 'nonneg'):
    t[f'q_{s}'] = t[f'W_{s}'] / t.W
t.to_csv(OUT, index=False)
cols = ['F_atm_sos', 'F_atm_g', 'F_w_sos', 'F_w_g', 'path_frac', 'q_linear', 'q_nonneg']
print(f'h2o_model {MODEL}: N = {len(t)}')
for k in (['W', 'albedo'], ['sza'], ['aot']):
    print(t.groupby(k)[cols].median().round(3).to_string())
