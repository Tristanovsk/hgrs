import numpy as np, xarray as xr, gasabs
from gasabs.terms import TermTransmittance
from hgrs.spectral_sensitivity import Gaussian
from hgrs.auxdata import SolarIrradiance
g = gasabs.open_gas_lut(); wl = g.wl.values
M = 1/np.cos(np.radians(40)) + 1/np.cos(np.radians(5))
P=1013.; o3=300*2.1415e-5; no2=3e-6; ch4=9.9e-3; W=20.
print('M', M)
bands = np.array([477,577,630,687,690,694,720,730,760,762,765,770,820,940,1000,1050,1075,1100,1130,1200,1270,1300,1575,1600,1605,1650,1700,2010,2040,2060,2080,2150,2200,2250,2300,2350])
fw = np.where(bands<1000, 7.5, 10.5)
sens = Gaussian(bands.astype(float), fw)
conv = lambda t: sens.convolve(xr.DataArray(t, coords={'wl':wl}, dims='wl')).values
def tt(**kw): return TermTransmittance(g, 0.35, **kw)
res = {}
for name, tau in [('O3', g.o3*o3), ('NO2', g.no2*no2), ('CH4', g.ch4*ch4), ('CO', g.co*P/1000), ('N2O(not used)', g.n2o*P/1000),
                  ('CO2 k=1', g.co2*P/1000), ('O4 k=1', g.o4*P/1000), ('O2 reptran k=1', g.o2*P/1000), ('H2O W=20', g.h2o*W)]:
    res[name] = 1-conv(np.exp(-M*tau.values))
import pandas as pd
df = pd.DataFrame(res, index=bands)*100
pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
print(df.round(3))
# kappa effect on Tg_other dir (as hGRS: path_length, lbl_o2b)
t_hgrs = tt(coupling='path_length', o2_model='lbl_o2b')
t_k1 = TermTransmittance(g, 1.0, coupling='path_length', o2_model='lbl_o2b')
a = conv(t_hgrs.other_gases('dir', M, P, o3, no2, ch4)); b = conv(t_k1.other_gases('dir', M, P, o3, no2, ch4))
print('\nTg_other dir: kappa 0.35 vs 1 (ratio-1, %)'); print(pd.Series((a/b-1)*100, index=bands).round(3).to_string())
# O2 models
print('\nO2 models, Tg_other dir')
out={}
for m in ('lbl_o2b','lbl','reptran'):
    out[m]=conv(tt(coupling='path_length', o2_model=m).other_gases('dir', M, P, o3, no2, ch4))
d=pd.DataFrame(out,index=bands); print(d.loc[[687,690,694,760,762,765,770]].round(4))
# h2o mean_tau vs representative, dir
tm = tt(coupling='path_length', o2_model='lbl_o2b', h2o_model='mean_tau'); tr = tt(coupling='path_length', o2_model='lbl_o2b', h2o_model='representative')
hm = conv(tm.water_vapor('dir', M, W)); hr = conv(tr.water_vapor('dir', M, W))
print('\nH2O dir W=20: absorption mean_tau, representative (%)')
print(pd.DataFrame({'mean_tau':(1-hm)*100,'repr':(1-hr)*100,'ratio':(1-hm)/(1-hr)}, index=bands).round(3).to_string())
np.save('bands.npy', bands)
