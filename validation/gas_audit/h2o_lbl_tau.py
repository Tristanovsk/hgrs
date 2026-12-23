"""Line-by-line H2O vertical optical thickness over 909-1081 nm (9250-11000 cm-1), as gasabs make_o2_lbl_lut.py:
HITRAN lines of all H2O isotopologues (HAPI), Voigt profiles, air + self broadening, wings 25 cm-1, no continuum,
AFGL US standard 0-25 km scaled to W0 = 20 kg m-2, step 0.005 cm-1, vacuum wavenumbers.

Usage (``pip install hitran-api``; internet access the first time, to fetch the lines into ``hitran_cache``)::

    python h2o_lbl_tau.py [n_processes] [afglus.dat of libRadtran]

Output: h2o_lbl_tau.nc in the current folder (5.6 MB; about 7 min with 8 processes)."""
import sys, time
from multiprocessing import Pool
import numpy as np, xarray as xr
import hapi

LO, HI, STEP, W0 = 9250., 11000., 0.005, 20.
AFGL = sys.argv[2] if len(sys.argv) > 2 else '/usr/local/share/libRadtran/data/atmmod/afglus.dat'
NA, M_H2O = 6.02214e23, 18.015e-3

def layers():
    z, p, T, air, _, _, h2o = np.loadtxt(AFGL, comments='#', usecols=range(7)).T
    o = np.argsort(z); z, p, T, air, h2o = z[o], p[o], T[o], air[o], h2o[o]
    k = z <= 25; z, p, T, air, h2o = z[k], p[k], T[k], air[k], h2o[k]
    dz = np.diff(z) * 1e5
    n = 0.5 * (h2o[1:] + h2o[:-1]) * dz                       # molec cm-2 per layer
    w = n.sum() * 1e4 * M_H2O / NA                            # kg m-2
    n *= W0 / w
    x = (0.5 * (h2o[1:] + h2o[:-1]) / (0.5 * (air[1:] + air[:-1]))) * W0 / w
    return n, np.sqrt(p[1:] * p[:-1]) / 1013.25, 0.5 * (T[1:] + T[:-1]), x, w

def one(args):
    i, n, p, T, x = args
    hapi.db_begin('hitran_cache')
    t = time.time()
    nu, xs = hapi.absorptionCoefficient_Voigt(SourceTables='H2Ow', OmegaRange=[LO, HI], OmegaStep=STEP,
                                              Environment={'p': p, 'T': T}, Diluent={'air': 1 - x, 'self': x},
                                              WavenumberWing=25., IntensityThreshold=1e-28, HITRAN_units=True)
    print(f'layer {i}: p {p:.3f} atm, T {T:.1f} K, x {x:.2e}, {time.time() - t:.0f} s', flush=True)
    return nu, xs * n

if __name__ == '__main__':
    hapi.db_begin('hitran_cache')
    if 'H2Ow' not in hapi.tableList():
        hapi.fetch_by_ids('H2Ow', [1, 2, 3, 4, 5, 6], LO - 30, HI + 30)
    n, p, T, x, w = layers()
    print(f'AFGL US H2O column {w:.2f} kg m-2 -> scaled to {W0}; {len(n)} layers', flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        res = pool.map(one, [(i, n[i], p[i], T[i], x[i]) for i in range(len(n))])
    nu = res[0][0]; tau = np.sum([r[1] for r in res], axis=0)
    xr.Dataset(dict(tau=('nu', tau)), coords=dict(nu=nu), attrs=dict(W0_kg_m2=W0, doc=__doc__)).to_netcdf('h2o_lbl_tau.nc')
    print('done', tau.max(), flush=True)
