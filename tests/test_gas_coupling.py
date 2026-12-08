"""hgrs.gas_coupling on gasabs (hGRS 2.2): coefficient tables by file or name, same transmittances."""
import numpy as np
import pytest

import gasabs
from hgrs.gas_coupling import GasTransmittance, resolve_table, TABLE_ALIASES


@pytest.fixture(scope='module')
def gas_lut():
    return gasabs.open_gas_lut()


def test_resolve_table(tmp_path):
    assert resolve_table(None) is None
    assert resolve_table('gas_coupling_ppld.csv') == gasabs.GAS_COUPLING_PPLD_FILE
    # name and path of hGRS 2.1 (file removed from hgrs/data/aux)
    for old in TABLE_ALIASES:
        assert resolve_table(old) == gasabs.GAS_COUPLING_PPLD_FULLRANGE_FILE
        assert resolve_table(f'/somewhere/hgrs/data/aux/{old}') == gasabs.GAS_COUPLING_PPLD_FULLRANGE_FILE
    own = tmp_path / 'my_table.csv'
    own.write_text(gasabs.GAS_COUPLING_PPLD_FILE.read_text())
    assert resolve_table(own) == own
    with pytest.raises(FileNotFoundError):
        resolve_table('no_such_table.csv')


def test_gas_transmittance_is_gasabs(gas_lut):
    args = ('atm', 2.5, 1013., 6.5e-3, 3e-6, 1e-2, 25.)
    a = GasTransmittance(gas_lut, 1.2, ppld_file='gas_coupling_ppld_full.csv').total(*args)
    b = gasabs.TermTransmittance(gas_lut, 1.2, ppld_file=gasabs.GAS_COUPLING_PPLD_FULLRANGE_FILE).total(*args)
    np.testing.assert_array_equal(a, b)
    assert isinstance(GasTransmittance(gas_lut, 1.), gasabs.TermTransmittance)
