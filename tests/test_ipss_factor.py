"""IPSS factor of the curvature of the Earth in the TOA LUT (lut_tables)."""
import numpy as np
import pytest
import xarray as xr

from hgrs.config.app_config import AppConfig
from hgrs.lut_tables import LUTTables, lut_radiance

COORDS = dict(model=["COAV_rh70", "WASO_rh0"], aot_ref=[0.0, 0.1], wl=[0.4, 0.865], sza=[0.0, 80.0],
              vza=[0.0, 30.0], azi=[0.0, 180.0])


def _files(tmp_path, **change):
    shape = [len(v) for v in COORDS.values()]
    xr.Dataset(dict(I=(("wind", *COORDS), np.ones([3] + shape))),
               coords=dict(wind=[0.5, 2.0, 4.0], **COORDS)).to_netcdf(tmp_path / "toa.nc")
    xr.Dataset(dict(Ttot_Ed=(("wind", "wl"), np.ones((3, 2)))),
               coords=dict(wind=[0.5, 2.0, 4.0], wl=COORDS["wl"])).to_netcdf(tmp_path / "trans.nc")
    xr.Dataset(dict(h2o=(("wl",), np.zeros(2))), coords=dict(wl=[400.0, 865.0])).to_netcdf(tmp_path / "gas.nc")
    coords = dict(COORDS, **change)
    xr.Dataset(dict(ipss_factor=(tuple(coords), np.full([len(v) for v in coords.values()], 1.03, np.float32))),
               coords=coords).to_netcdf(tmp_path / "ipss.nc")


def _tables(tmp_path, ipss="ipss.nc"):
    return LUTTables(lut_file=tmp_path / "toa.nc", trans_lut_file=tmp_path / "trans.nc",
                     abs_gas_file=tmp_path / "gas.nc", ipss_file=None if ipss is None else tmp_path / ipss)


def test_radiance_times_factor(tmp_path):
    _files(tmp_path)
    lut = _tables(tmp_path).aero_lut
    np.testing.assert_allclose(lut_radiance(lut, "COAV_rh70"), 1.03, rtol=1e-6)


def test_without_table_radiance_unchanged(tmp_path):
    _files(tmp_path)
    for ipss in (None, "missing.nc"):
        np.testing.assert_array_equal(lut_radiance(_tables(tmp_path, ipss).aero_lut, "WASO_rh0"), 1.0)


def test_grid_mismatch_is_an_error(tmp_path):
    _files(tmp_path, vza=[0.0, 40.0])
    with pytest.raises(ValueError, match="vza"):
        _tables(tmp_path)


def test_config_switch(tmp_path):
    base = dict(path=dict(data_root=str(tmp_path), toa_lut="toa.nc"))
    assert AppConfig.from_mapping(dict(path=dict(base["path"], ipss_lut="ipss.nc"))).ipss_lut_path() == \
        tmp_path / "ipss.nc"
    assert AppConfig.from_mapping(dict(path=dict(base["path"], ipss_lut=None))).ipss_lut_path() is None
