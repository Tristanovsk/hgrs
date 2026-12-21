import numpy as np, xarray as xr, gasabs, pandas as pd
from gasabs.terms import TermTransmittance
from hgrs.spectral_sensitivity import Gaussian
from hgrs.auxdata import SolarIrradiance
from scipy.optimize import brentq
pd.set_option('display.width',250)
g = gasabs.open_gas_lut(); wl = g.wl.values
M = 1/np.cos(np.radians(40)) + 1/np.cos(np.radians(5))
P=1013.; o3=300*2.1415e-5; no2=3e-6; ch4=9.9e-3; W=20.
bands = np.load('bands.npy').astype(float)
fw = np.where(bands<1000, 7.5, 10.5)
sens = Gaussian(bands, fw)
conv = lambda t: sens.convolve(xr.DataArray(t, coords={'wl':wl}, dims='wl')).values
tm = TermTransmittance(g, 0.35, coupling='path_length', o2_model='lbl_o2b')
tr = TermTransmittance(g, 0.35, coupling='path_length', o2_model='lbl_o2b', h2o_model='representative')
# 1. W bias: fit-band set 931-1060 approx -> use 940 band only (proxy) and also 1000
i940 = list(bands).index(940)
Tref = conv(tr.water_vapor('dir', M, W))
f = lambda w: conv(tm.water_vapor('dir', M, w))[i940] - Tref[i940]
Wp = brentq(f, 5, 40); print('W giving mean_tau T940 = repr T940(20):', round(Wp,2))
Tm = conv(tm.water_vapor('dir', M, Wp))
print('T_meantau(W\') / T_repr(20) - 1 (%) [>0: correction too weak]')
print(pd.Series((Tm/Tref-1)*100, index=bands.astype(int)).round(2).to_string())
# 2. tcwv linear interpolation (hGRS Twv LUT nodes 15, 20)
for Wq,(a,b) in [(17.5,(15,20)),(27.5,(25,30)),(8.75,(7.5,10)),(55,(50,60))]:
    ex = conv(np.exp(-M*Wq*g.h2o.values)); ta=conv(np.exp(-M*a*g.h2o.values)); tb=conv(np.exp(-M*b*g.h2o.values))
    lin = ta + (Wq-a)/(b-a)*(tb-ta)
    s = pd.Series((lin/ex-1)*100, index=bands.astype(int))
    print(f'linear interp W={Wq}: max {s.abs().max():.3f}% at', s.abs().idxmax(), ' 720:%.3f 820:%.3f 940:%.3f 1130:%.3f 1300:%.3f'%(s[720],s[820],s[940],s[1130],s[1300]))
# 3. D/A
D = conv(tm.total('dir', M, P, o3, no2, ch4, W))
A = conv(tm.other_gases('dir', M, P, o3, no2, ch4)) * conv(np.exp(-M*W*g.h2o.values))
print('\nD/A - 1 (%): conv(total dir) / [conv(other dir) conv(h2o dir)]')
print(pd.Series((D/A-1)*100, index=bands.astype(int)).round(3).to_string())
# 4. smile +1 nm, solar weighting
sens2 = Gaussian(bands+1, fw); conv2 = lambda t: sens2.convolve(xr.DataArray(t, coords={'wl':wl}, dims='wl')).values
F0 = SolarIrradiance().tsis.interp(wl=wl).values
T = tm.total('dir', M, P, o3, no2, ch4, W)
Tc = conv(T); Ts = conv(T*F0)/conv(F0)
print('\n+1 nm shift and solar weighting (dT/T %)')
print(pd.DataFrame({'T':Tc,'shift+1nm':(conv2(T)/Tc-1)*100,'F0-weighted':(Ts/Tc-1)*100}, index=bands.astype(int)).round(3).to_string())
# 6. pressure
for p in (1000., 990.):
    print('P', p, 'Tg_other dir ratio vs 1013 at 687,760,762,1270,1600:', np.round((conv(tm.other_gases('dir', M, p, o3, no2, ch4))/conv(tm.other_gases('dir', M, 1013, o3, no2, ch4)))[[3,8,9,20,23]]-1,4))
