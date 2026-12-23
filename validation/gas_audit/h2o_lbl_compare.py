"""H2O 931-1060 nm: line-by-line (HITRAN, h2o_lbl_tau.nc) against the hGRS models mean_tau and representative.
1. band transmittances (EnMAP-like Gaussian bands); 2. W retrieved by each model from line-by-line spectra
(fit Twv(W) (a wl + b) over 931-1061 nm, as the direct-beam hGRS fit).

Usage, with h2o_lbl_tau.nc of h2o_lbl_tau.py in the current folder and PYTHONPATH pointing to an hGRS checkout that has
the h2o_model setting (feature/h2o-model-setting, b70f7c4) and gasabs 0.4.1::

    python h2o_lbl_compare.py [shift_nm]     # shift added to the line-by-line wavelengths, e.g. -0.27 (air)"""
import sys, numpy as np, xarray as xr
import gasabs
from scipy.optimize import least_squares
from hgrs.gas_coupling import GasTransmittance
from hgrs.lut_tables import TWV_TCWV
SHIFT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.     # nm added to the LBL wavelengths (air/vacuum test)
g = gasabs.open_gas_lut()        # the same table as hgrs/data/lut/lut_abs_opt_thickness_normalized.nc
wl = g.wl.values
L = xr.open_dataset('h2o_lbl_tau.nc'); W0 = L.attrs['W0_kg_m2']
lam = 1e7 / L.nu.values + SHIFT; tau = L.tau.values
edges = np.r_[wl[0] - (wl[1] - wl[0]) / 2, 0.5 * (wl[1:] + wl[:-1]), wl[-1] + (wl[-1] - wl[-2]) / 2]
cell = np.digitize(lam, edges) - 1
sel = (wl > lam.min() + 1) & (wl < lam.max() - 1)
idx = np.flatnonzero(sel)
def lbl_table(m):
    t = np.ones((len(TWV_TCWV), len(wl)))
    ok = (cell >= idx[0]) & (cell <= idx[-1])
    c, tt = cell[ok], tau[ok]
    cnt = np.bincount(c, minlength=len(wl))
    for k, w in enumerate(TWV_TCWV):
        s = np.bincount(c, weights=np.exp(-m * w / W0 * tt), minlength=len(wl))
        t[k, cnt > 0] = s[cnt > 0] / cnt[cnt > 0]
    return t
cen = np.arange(931., 1062., 10.); fwhm = 11.
srf = np.exp(-0.5 * ((wl[None] - cen[:, None]) / (fwhm / 2.355)) ** 2) * sel; srf /= srf.sum(1, keepdims=True)
models = {'mean_tau': GasTransmittance(g, 0.35, h2o_model='mean_tau'), 'representative': GasTransmittance(g, 0.35, h2o_model='representative')}
x = cen / 1e3
def fit(tb, y):
    f = lambda p: np.array([np.interp(p[0], TWV_TCWV, tb[:, i]) for i in range(len(cen))]) * (p[1] * x + p[2]) - y
    return least_squares(f, [2, -0.04, 0.1], bounds=([0, -10, -10], [60, 10, 10])).x[0]
for m in (2.2, 3.0):
    tabs = {'lbl': lbl_table(m) @ srf.T}
    tabs.update({k: v.water_vapor_table('dir', m, TWV_TCWV).values @ srf.T for k, v in models.items()})
    k20 = list(TWV_TCWV).index(20.)
    print(f'\nair mass {m}, W = 20 kg m-2: band transmittance  (LBL shift {SHIFT} nm)')
    print('  band   LBL     mean_tau  repr.   | absorbed fraction / LBL: mean_tau  repr.')
    for i, c in enumerate(cen):
        a = 1 - tabs['lbl'][k20, i]
        print(f'  {c:5.0f}  {tabs["lbl"][k20, i]:.4f}  {tabs["mean_tau"][k20, i]:.4f}   {tabs["representative"][k20, i]:.4f}  |'
              f'  {(1 - tabs["mean_tau"][k20, i]) / a:.3f}  {(1 - tabs["representative"][k20, i]) / a:.3f}')
    print(f'  W retrieved from LBL spectra (direct-beam fit 931-1061 nm):  true  mean_tau  repr.')
    surf = -0.04 * x + 0.1
    for w in (5., 10., 15., 20., 30., 40.):
        y = np.array([np.interp(w, TWV_TCWV, tabs['lbl'][:, i]) for i in range(len(cen))]) * surf
        a, b = fit(tabs['mean_tau'], y), fit(tabs['representative'], y)
        print(f'    {w:5.1f}  {a:6.2f} ({a / w:.3f})  {b:6.2f} ({b / w:.3f})')
