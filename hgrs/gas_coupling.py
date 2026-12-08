r'''
Coupling of the gaseous absorption with the scattering: gaseous transmittance of each term of the TOA signal.

Since hGRS 2.2 the implementation and its tables are in the package ``gasabs``
(https://github.com/Tristanovsk/gasabs): :py:class:`GasTransmittance` is ``gasabs.TermTransmittance``, which
reproduces hGRS 2.1.0 bit for bit. The photon path-length model of the path reflectance (``'atm'``) and of the
water-leaving signal (``'w'``) is applied per absorption window; the O2 absorption of the O2-B (and O2-A) band
is computed line by line (``o2_model`` ``'lbl_o2b'``, ``'lbl'``) or from REPTRAN (``'reptran'``). See
``gasabs.terms`` for the equations and the methods notebook of the documentation for the analysis.

The coefficient table (``gas_coupling_table`` of the configuration) is a CSV file, or the name of a table of
gasabs (:py:func:`resolve_table`): ``gas_coupling_ppld.csv`` (default, 684-990 nm) or
``gas_coupling_ppld_fullrange.csv`` (364-2500 nm; former name ``gas_coupling_ppld_full.csv``).
'''

from pathlib import Path

import gasabs
from gasabs import O2_LBL_FILE, S2_MIN, O2LineByLine, path_length_transmittance
from gasabs.terms import GAS_COUPLINGS, O2_MODELS, O2B_MAX, TermTransmittance

PPLD_FILE = gasabs.GAS_COUPLING_PPLD_FILE
#: tables of hGRS 2.1 now in gasabs under another name
TABLE_ALIASES = {'gas_coupling_ppld_full.csv': 'gas_coupling_ppld_fullrange.csv'}

__all__ = ['GasTransmittance', 'resolve_table', 'O2LineByLine', 'path_length_transmittance', 'PPLD_FILE', 'O2_LBL_FILE',
           'S2_MIN', 'GAS_COUPLINGS', 'O2_MODELS', 'O2B_MAX', 'TABLE_ALIASES']


def resolve_table(table):
    '''
    Coefficient table of the photon path-length model: an existing file, else a table of gasabs by its name
    (or the name of hGRS 2.1, :py:data:`TABLE_ALIASES`; the folder is ignored).

    :param table: path or file name; None: None (default table)
    :raises FileNotFoundError: neither a file nor a table of gasabs
    '''
    if table is None:
        return None
    path = Path(str(table))
    if path.is_file():
        return path
    name = TABLE_ALIASES.get(path.name, path.name)
    try:
        return gasabs.table_file(name)
    except KeyError:
        raise FileNotFoundError(f'gas coupling table {table!s} not found, and {name!r} is not a table of gasabs '
                                f'({sorted(gasabs.registry())})') from None


class GasTransmittance(TermTransmittance):
    '''
    ``gasabs.TermTransmittance`` with the coefficient table resolved by :py:func:`resolve_table`.

    :param gas_lut: gaseous LUT (normalized optical thicknesses, ``wl`` in nm)
    :param coef_abs_scat: factor of the O2, O4 and CO2 optical thickness outside the windows
    :param coupling: ``'path_length'`` or ``'decoupled'``
    :param o2_model: ``'lbl_o2b'``, ``'lbl'`` or ``'reptran'``
    :param ppld_file: coefficient table (file or table name of gasabs); None: ``gas_coupling_ppld.csv``
    '''

    def __init__(self, gas_lut, coef_abs_scat, coupling='path_length', o2_model='lbl_o2b', ppld_file=None):
        super().__init__(gas_lut, coef_abs_scat, coupling=coupling, o2_model=o2_model,
                         ppld_file=resolve_table(ppld_file))
