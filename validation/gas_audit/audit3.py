import numpy as np, xarray as xr, gasabs, pandas as pd
from gasabs.terms import TermTransmittance
from hgrs.spectral_sensitivity import Gaussian
from hgrs.gas_coupling import GasTransmittance
g = gasabs.open_gas_lut(); wl = g.wl.values
M = 1/np.cos(np.radians(40)) + 1/np.cos(np.radians(5))
P=1013.; o3=300*2.1415e-5; no2=3e-6; ch4=9.9e-3; W=20.
bands = np.load('bands.npy').astype(float)
fw = np.where(bands<1000, 7.5, 10.5)
sens = Gaussian(bands, fw)
conv = lambda t: sens.convolve(xr.DataArray(t, coords={'wl':wl}, dims='wl')).values
out={}
for name,tab in [('default',None),('fullrange','gas_coupling_ppld_fullrange.csv')]:
    gt = GasTransmittance(g, 0.35, coupling='path_length', o2_model='lbl_o2b', ppld_file=tab)
    Td = conv(gt.total('dir', M, P, o3, no2, ch4, W, 0.1))
    Ta = conv(gt.total('atm', M, P, o3, no2, ch4, W, 0.1))
    Tw = conv(gt.total('w', M, P, o3, no2, ch4, W, 0.1))
    out[name+' Tdir']=Td; out[name+' f_path']=Ta/Td; out[name+' f_w=Td/Tw']=Td/Tw
df=pd.DataFrame(out,index=bands.astype(int)); print(df.round(4).to_string())
