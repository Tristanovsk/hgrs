'''
v1.0.0 open and visualize
v1.0.1 orient North of rasters (waiting for proper georeference)
v1.0.2 improvement of solar irradiance data and convolution for reflectance conversion
v1.0.3 development of the process kernel
v1.0.4 reorganizing modules
v1.0.5 investigate solar irradiance reference model
v1.0.6: add reprojection feature
v1.0.7: 2025-11-07 correct bug for Earth-Sun distance, option to remove bad EnMAP bands, refactoring
v1.1.0: new processor for aerosol optical thickness based on non-negativity of retrieved reflectance
v1.1.1: clean up and check which function gaussian, supergaussian is the most suited for spectral integration
v1.1.2: set windows at [1,1] for filter2D (smoothing), need to improve smoothing
v1.2.0dev0: merge of antoine_refactor (EMIT, Hyperion, Tanager drivers, configuration package)
v1.2.0: drivers subpackage (EnMAP, PRISMA, EMIT, Hyperion, Tanager), configuration package and user settings, numpy speed-ups
v2.0.0: coupling of the gaseous absorption with the scattering (path-length model), line-by-line O2 in the O2-B band, water vapor fit over 931-1060 nm
v2.1.0: solar spectrum of the L1 drivers, image catalog, experimental priors and EnMAP detector correction, faster convolution and lower memory use
v2.2.0: gaseous absorption from the package gasabs, Earth curvature correction of the TOA LUT (IPSS), LUT download from Zenodo
v2.2.1: gasabs>=0.2,<0.5
'''
__version__ = '2.2.1'

from .utils import Reproj, Misc
from .auxdata import AuxData, SolarIrradiance
from .hgrs_kernel import Algo, WaterVapor, Aerosol, Product, Spectral
from .hgrs_process import Process
from .drivers import (get_driver, EnmapDriver, PrismaDriver, TanagerDriver, EmitDriver,
                      HyperionDriver)
from .driver import Driver  # deprecated
from .config import (
    AerosolCorrectionConfig,
    AerosolParameters,
    AtmosphericCorrectionConfig,
    ProductCorrectionConfig,
    SensorDescription,
    WaterVaporConfig,
    WaterParameters,
)


import logging

# package logger: the level and handlers are left to the calling application
logging.getLogger(__name__).addHandler(logging.NullHandler())
