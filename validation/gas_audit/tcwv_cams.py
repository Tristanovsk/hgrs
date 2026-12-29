'''TCWV at the EnMAP AERONET-OC matchups: AERONET-OC, CAMS and the hGRS versions of runs p2 and p3 (section 12 of
AUDIT_gas_transmittance.md).

CAMS: the forecast file of each matchup (matchups.csv, column cams; 0.4 deg, 3 h), nearest grid point and time, as
hGRS. Bilinear interpolation in space and linear in time is also computed where it works (it fails on the daily
files of 2025-2026); where both exist they agree (ratio 1.000, RMSD 0.95 kg m-2).
The air mass is 1/cos(SZA) + 1 (SZA from the overpass time; the viewing angle of EnMAP is near nadir), and Rrs(667)
from AERONET-OC is the turbidity indicator.

Usage: python tcwv_cams.py <hgrs_validation folder>     (folder with matchups.csv, aeronet_at_overpass.nc and
compare_p3/; writes tcwv_cams.csv in the current folder)'''
import sys
import numpy as np, pandas as pd, xarray as xr

B = sys.argv[1]
VERSIONS = ('p2_base', 'p2_h2o_rep', 'p3_nonneg', 'p3_rep_nonneg')


def sza(t, lat, lon):
    t = pd.Timestamp(t)
    h = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (t.dayofyear - 1 + (h - 12) / 24)
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.radians((h * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.degrees(np.arccos(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)))


m = pd.read_csv(f'{B}/matchups.csv', parse_dates=['time']).rename(columns={'cams': 'cams_file'})
m['matchup'] = m['product'] + '__' + m.site
a = xr.open_dataset(f'{B}/aeronet_at_overpass.nc')
m = m.merge(pd.DataFrame(dict(matchup=a.matchup.values, tcwv_aer=a.tcwv.values, lag=a.lag_min.values)), on='matchup', how='left')
rows = []
for f, grp in m.groupby('cams_file'):
    c0 = xr.open_dataset(f).tcwv
    if 'forecast_period' in c0.dims:
        c0 = c0.stack(tb=['forecast_period', 'forecast_reference_time']).swap_dims({'tb': 'valid_time'}).sortby(
            'valid_time').rename({'valid_time': 'time'}).drop_vars('tb')
    elif 'time' not in c0.dims and 'valid_time' in c0.dims:
        c0 = c0.rename({'valid_time': 'time'})
    for _, r in grp.iterrows():
        lon = r.lon if r.lon <= 180 else r.lon - 360
        t = pd.Timestamp(r.time)
        t = np.datetime64(t.tz_localize(None) if t.tzinfo else t, 'ns')
        near = float(c0.sel(latitude=r.lat, longitude=lon, method='nearest').sel(time=t, method='nearest'))
        il, io = int(np.argmin(abs(c0.latitude.values - r.lat))), int(np.argmin(abs(c0.longitude.values - lon)))
        it = int(np.argmin(abs(c0.time.values - t)))
        box = c0.isel(latitude=slice(max(il - 3, 0), il + 4), longitude=slice(max(io - 3, 0), io + 4),
                      time=slice(max(it - 2, 0), it + 3)).sortby('latitude')
        try:
            bil = float(box.interp(latitude=r.lat, longitude=lon).interp(time=t))
        except ValueError:
            bil = np.nan
        rows.append(dict(matchup=r.matchup, cams=near, cams_bil=bil))
m = m.merge(pd.DataFrame(rows), on='matchup')
for v in VERSIONS:
    d = xr.open_dataset(f'{B}/compare_p3/matchups_{v}.nc')
    e = pd.DataFrame({'matchup': d.matchup.values, v: d.tcwv_enmap.values})
    if v == 'p3_rep_nonneg':
        e['r667'] = d.Rrs_aeronet.sel(wl_aeronet=667, method='nearest').values
    m = m.merge(e, on='matchup', how='left')
q = m[m.matchup.isin(set(pd.read_csv(f'{B}/compare_p3/matchups_qc.csv').matchup))].copy()
q['sza'] = [sza(t, la, lo) for t, la, lo in zip(q.time, q.lat, q.lon)]
q['M'] = 1 / np.cos(np.radians(q.sza)) + 1
q['r667'] = q.r667.fillna(q.r667.median())
q.to_csv('tcwv_cams.csv', index=False)


def stats(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    return dict(n=int(ok.sum()), ratio=np.median(y / x), p25=np.quantile(y / x, .25), p75=np.quantile(y / x, .75),
                bias=np.mean(y - x), rmsd=np.sqrt(np.mean((y - x) ** 2)), r=np.corrcoef(x, y)[0, 1], slope=np.polyfit(x, y, 1)[0])


ok = q.cams_bil.notna()
print(f'{len(q)} QC matchups; CAMS bilinear for {ok.sum()}: bilinear / nearest {np.median(q.cams_bil[ok] / q.cams[ok]):.3f}, '
      f'RMSD {np.sqrt(np.mean((q.cams_bil[ok] - q.cams[ok]) ** 2)):.2f} kg m-2')
for ref in ('cams', 'tcwv_aer'):
    print(f'\nreference {ref}')
    print(pd.DataFrame({k: stats(q[ref].values, q[k].values) for k in ('tcwv_aer', 'cams', *VERSIONS) if k != ref}).T.round(3).to_string())
q = q.assign(aer_cams=q.tcwv_aer / q.cams, rep_cams=q.p3_rep_nonneg / q.cams, rep_aer=q.p3_rep_nonneg / q.tcwv_aer)
print('\nby CAMS column (kg m-2)')
for lo, hi in ((0, 15), (15, 25), (25, 80)):
    s = q[(q.cams >= lo) & (q.cams < hi)]
    print(f'  {lo}-{hi}: n {len(s)}, air mass {s.M.median():.2f}, AERONET/CAMS {s.aer_cams.median():.2f}, '
          f'p3_rep_nonneg/CAMS {s.rep_cams.median():.2f}, /AERONET {s.rep_aer.median():.2f}')
print('\nby site')
print(q.groupby('site').agg(n=('matchup', 'size'), aeronet=('tcwv_aer', 'median'), cams=('cams', 'median'),
                            aer_cams=('aer_cams', 'median'), rep_cams=('rep_cams', 'median'),
                            rep_aer=('rep_aer', 'median')).round(2).to_string())
y = np.log(q.rep_cams)
cols = {'ln W': np.log(q.cams), 'M': q.M, 'Rrs667': q.r667}
print(f'\nln(p3_rep_nonneg / CAMS) regressions; corr(ln W, M) = {np.corrcoef(cols["ln W"], q.M)[0, 1]:.2f}')
for xs in (['ln W'], ['M'], ['Rrs667'], ['ln W', 'M'], ['ln W', 'M', 'Rrs667']):
    X = np.c_[np.ones(len(q)), *[cols[v] for v in xs]]
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    p = X @ c
    print(f'  {" + ".join(xs):22s} coefficients {np.round(c[1:], 3)}  R2 {1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum():.2f}')
print('\nwithin-site trend, d ln(p3_rep_nonneg / CAMS) / d ln W (sites with >= 5 matchups)')
for s, g in q.groupby('site'):
    if len(g) >= 5:
        print(f'  {s:15s} n {len(g):2d}  {np.polyfit(np.log(g.cams), np.log(g.rep_cams), 1)[0]:+.2f}  '
              f'(W {g.cams.min():.0f}-{g.cams.max():.0f} kg m-2)')
x, yv = q.cams.values, q.p3_rep_nonneg.values
k = ~q.site.isin(['Lucinda', 'Venise', 'Lake_Erie']).values
pair = [(yv[j] - yv[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)) if abs(x[j] - x[i]) > 1]
print(f'\nslope of p3_rep_nonneg on CAMS: OLS {np.polyfit(x, yv, 1)[0]:.2f}, without the single-matchup sites '
      f'{np.polyfit(x[k], yv[k], 1)[0]:.2f} (n {k.sum()}), median of pairwise slopes {np.median(pair):.2f}')
