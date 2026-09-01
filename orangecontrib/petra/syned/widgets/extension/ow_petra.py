import os
import sys
import numpy
import scipy.constants as codata
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

from syned.storage_ring.magnetic_structures.undulator import Undulator
from syned.storage_ring.magnetic_structures.wiggler import Wiggler
from syned.storage_ring.light_source import LightSource, ElectronBeam
from syned.beamline.beamline import Beamline

from AnyQt.QtGui import QPalette, QColor, QFont
from AnyQt.QtWidgets import QMessageBox, QApplication
from AnyQt.QtCore import QRect

from orangewidget import gui
from orangewidget import widget
from orangewidget.settings import Setting
from orangewidget.widget import Output

# OASYS2 imports
from oasys2.widget.widget import OWWidget, OWAction
from oasys2.widget import gui as oasysgui
from oasys2.widget.util import congruence
from oasys2.widget.gui import ConfirmDialog

import orangecanvas.resources as resources

from orangecontrib.wofry.widgets.gui.python_script import PythonScript  # NOTE: existing dependency

from oasys2.canvas.util.canvas_util import add_widget_parameters_to_module

m2ev = codata.c * codata.h / codata.e

VERTICAL = 1
HORIZONTAL = 2
BOTH = 3

#
# ID database
#
# The database is a dictionary {id_name: {parameters}}. "id_name" is the unique
# identifier of the insertion device and is used as key everywhere in this widget.
# Each entry holds:
#     id_name            (str)   unique identifier, e.g. "PETRA PB11"
#     label              (str)   text shown in the combo box
#     ring               (str)   storage ring the device belongs to
#     device_type        (str)   "undulator" or "wiggler"
#     id_period          (float) period [m]
#     id_period_mm       (float) period [mm]
#     number_of_periods  (float)
#     id_length          (float) length [m]
#     id_minimum_gap_mm  (float) minimum gap [mm]
#     gap_method         (str)   key of GAP_METHODS, see below
#     gap_params         (dict)  {parameter name: value} for that method
#     Kmax               (float) deflection parameter at the minimum gap
#     beamline_name, date, reference1..3, comment    (str) documentation only
#
# See the header of the yaml file for the input units.
#

NONE_LABEL = "<None>"  # first entry of the combo box, means "no ID selected"

DEFAULT_MINIMUM_GAP_MM = 30.0  # used when the database does not provide a minimum gap

YAML_ID_ROOT_KEY = "IDs"  # top level key of the yaml file holding the list of devices


def to_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def K_from_magnetic_field(B, id_period):  # id_period in m
    return B * id_period * codata.e / (2 * numpy.pi * codata.m_e * codata.c)


#
# Gap parametrization methods
#
# Each device of the database says, with its "gap_method" key, which formula
# relates its gap to its deflection parameter K. A method is described by:
#     parameters  (tuple) names of its parameters, in the order they are shown
#                         in the "Gap parametrization" box of the Settings tab
#     K_from_gap  (func)  K(gap_mm, parameters dictionary), gap_mm scalar or array
#     gap_from_K  (func)  the analytical inverse, or None to invert numerically
#     formula     (str)   shown in the Info tab
#     script      (str)   code used by the generated python script; it receives
#                         gap_mm and gap_parameters and must define Karray
#
# "LU" is the period [mm] used by the parametrization. It usually equals the
# period of the device, and defaults to it when the database does not give it.
#

GAP_METHOD_ESRF_EXP = "esrf-exp"
GAP_METHOD_PETRA3_LINEAR = "petra3-linear"
GAP_METHOD_ESRF_APPLE = "esrf-apple"

ESRF_EXP_MAX_COEFFICIENTS = 6  # A1...A6, i.e. at most three harmonics


def esrf_exp_amplitudes_and_decays(p):
    """Split the A1...A6 coefficients into amplitudes and decays.

    The vector A = [A1, A2, ...] is ALWAYS the amplitudes followed by the decays:
        A = [B_1, ..., B_n, alpha_1, ..., alpha_n]
    so how many harmonics it describes follows from how many coefficients are
    given, not from a fixed layout. Coefficients are filled from the left and the
    unused ones left at zero, so trailing zeros are dropped before splitting:
        A1, A2 given          -> 1 harmonic:  B_1 = A1, alpha_1 = A2
        A1...A4 given         -> 2 harmonics: B = A1, A2   alpha = A3, A4
        A1...A6 given         -> 3 harmonics: B = A1..A3   alpha = A4..A6
    A zero between non-zero coefficients is a real value (a harmonic with no
    amplitude) and is kept.
    """
    A = [p.get("A%d" % (i + 1), 0.0) or 0.0 for i in range(ESRF_EXP_MAX_COEFFICIENTS)]

    while A and A[-1] == 0: A.pop()  # trailing zeros mean "not given"

    n_harmonics = len(A) // 2  # an odd leftover coefficient cannot be paired, so it is ignored

    return A[:n_harmonics], A[n_harmonics:2 * n_harmonics]


def K_from_gap_esrf_exp(gap_mm, p):
    """K from the sum of exponentials used by the ESRF database.

    B = Sum_i B_i * exp(-pi * alpha_i * i * gap / LU),  i = 1...n
    with n the number of harmonics implied by the coefficients given.
    """
    gap = numpy.asarray(gap_mm, dtype=float)
    amplitudes, decays = esrf_exp_amplitudes_and_decays(p)

    B = numpy.zeros_like(gap)
    for i, (amplitude, decay) in enumerate(zip(amplitudes, decays)):
        if amplitude == 0: continue
        B = B + amplitude * numpy.exp(-numpy.pi * decay * (i + 1) * gap / p["LU"])

    return K_from_magnetic_field(B, 1e-3 * p["LU"])


def K_from_gap_esrf_apple(gap_mm, p):
    """Apple undulators. Also (WRONG!) applied to helical undulators."""
    gap = numpy.asarray(gap_mm, dtype=float)

    B = p["A1"] * numpy.exp(-numpy.pi * (gap - p["gap0"]) / p["LU"])

    return K_from_magnetic_field(B, 1e-3 * p["LU"])


def K_from_gap_petra3_linear(gap_mm, p):
    """K from the Petra3Undulator Tango server: K = A * exp(B*x - C*x^2), x = gap/LU."""
    x = numpy.asarray(gap_mm, dtype=float) / p["LU"]

    return p["A"] * numpy.exp(p["B"] * x - p["C"] * x ** 2)


def gap_from_K_petra3_linear(K, p):
    """Inverse of K_from_gap_petra3_linear: gap = LU * (B + sqrt(B^2 - 4*C*ln(K/A))) / (2*C).

    Returns nan where K cannot be reached by the parametrization, so that the
    caller can fall back to the numerical inversion.
    """
    A, B, C = p["A"], p["B"], p["C"]
    if A == 0 or C == 0: return numpy.nan

    with numpy.errstate(divide='ignore', invalid='ignore'):
        discriminant = B ** 2 - 4 * C * numpy.log(numpy.asarray(K, dtype=float) / A)
        x = (B + numpy.sqrt(discriminant)) / (2 * C)

    return p["LU"] * x


GAP_METHODS = {
    GAP_METHOD_ESRF_EXP: {
        "parameters": ("A1", "A2", "A3", "A4", "A5", "A6", "LU"),
        "K_from_gap": K_from_gap_esrf_exp,
        "gap_from_K": None,  # inverted numerically
        "formula"   : "A = [A1, A2, ...] = [B_1, ..., B_n, alpha_1, ..., alpha_n]\n"
                      "        (n = half the number of coefficients given)\n"
                      "B(gap) = Sum_i B_i * exp(-pi * alpha_i * i * gap / LU),  i = 1...n\n"
                      "K(gap) = B(gap) * (LU * 1e-3) * e / (2 * pi * m_e * c)",
        "script"    : """
# A is the amplitudes followed by the decays, so the number of harmonics
# follows from how many coefficients are given (trailing zeros = not given)
A = [gap_parameters['A%d' % (i + 1)] for i in range(6)]
while A and A[-1] == 0: A.pop()
n_harmonics = len(A) // 2

Bmax = numpy.zeros_like(gap_mm)
for i in range(n_harmonics):
    Bmax += A[i] * numpy.exp(-numpy.pi * A[i + n_harmonics] * (i + 1) * gap_mm / gap_parameters['LU'])

Karray = Bmax * (gap_parameters['LU'] * 1e-3) * codata.e / (2 * numpy.pi * codata.m_e * codata.c)
""",
        },
    GAP_METHOD_PETRA3_LINEAR: {
        "parameters": ("A", "B", "C", "LU"),
        "K_from_gap": K_from_gap_petra3_linear,
        "gap_from_K": gap_from_K_petra3_linear,
        "formula"   : "K(gap) = A * exp(B * (gap / LU) - C * (gap / LU)^2)\n"
                      "gap(K) = LU * (B + sqrt(B^2 - 4 * C * ln(K / A))) / (2 * C)",
        "script"    : """
x = gap_mm / gap_parameters['LU']
Karray = gap_parameters['A'] * numpy.exp(gap_parameters['B'] * x - gap_parameters['C'] * x**2)
""",
        },
    GAP_METHOD_ESRF_APPLE: {
        "parameters": ("A1", "LU", "gap0"),
        "K_from_gap": K_from_gap_esrf_apple,
        "gap_from_K": None,  # inverted numerically
        "formula"   : "B(gap) = A1 * exp(-pi * (gap - gap0) / LU)\n"
                      "K(gap) = B(gap) * (LU * 1e-3) * e / (2 * pi * m_e * c)\n"
                      "WARNING: helical/apple undulators are not properly implemented (wrong results)",
        "script"    : """
Bmax = gap_parameters['A1'] * numpy.exp(-numpy.pi * (gap_mm - gap_parameters['gap0']) / gap_parameters['LU'])
Karray = Bmax * (gap_parameters['LU'] * 1e-3) * codata.e / (2 * numpy.pi * codata.m_e * codata.c)
""",
        },
    }

GAP_METHOD_NAMES = list(GAP_METHODS.keys())  # only used to report the available methods

DEFAULT_GAP_METHOD = GAP_METHOD_ESRF_EXP

# number of parameter fields of the "Gap parametrization" box: the widest method
N_GAP_PARAMETERS = max(len(method["parameters"]) for method in GAP_METHODS.values())


def gap_method_parameter_names(gap_method):
    return GAP_METHODS[gap_method]["parameters"] if gap_method in GAP_METHODS else ()


def K_from_gap(gap_mm, gap_method, gap_params):
    """Deflection parameter of a device at a given gap. gap_mm may be an array."""
    if gap_method not in GAP_METHODS: return numpy.zeros_like(numpy.asarray(gap_mm, dtype=float))

    K = GAP_METHODS[gap_method]["K_from_gap"](gap_mm, gap_params)

    return K if numpy.ndim(K) > 0 else float(K)


def gap_from_K(K, gap_method, gap_params):
    """Gap giving a deflection parameter K, or nan if the method has no analytical inverse."""
    inverse = GAP_METHODS[gap_method]["gap_from_K"] if gap_method in GAP_METHODS else None
    if inverse is None: return numpy.nan

    gap = inverse(K, gap_params)

    return gap if numpy.ndim(gap) > 0 else float(gap)


def normalize_gap_parameters(gap_method, gap_params, id_period_mm=None, id_name=""):
    """Check the parameters of a method and return them as a complete dictionary."""
    if gap_method not in GAP_METHODS:
        raise ValueError('"%s": unknown gap method "%s", use one of: %s'
                         % (id_name, gap_method, ", ".join(GAP_METHOD_NAMES)))

    names = gap_method_parameter_names(gap_method)

    unknown = [key for key in gap_params if key not in names]
    if unknown:
        print('Warning: "%s": parameters ignored by the %s method: %s'
              % (id_name, gap_method, ", ".join(sorted(unknown))))

    parameters = {}
    for name in names:
        value = to_float(gap_params.get(name, None))
        if value is None:
            # LU defaults to the period of the device, gap0 to the ESRF reference gap
            if   name == "LU" and id_period_mm: value = id_period_mm
            elif name == "gap0":                value = 20.0
            else:
                value = 0.0
                print('Warning: "%s": missing parameter %s of the %s method, set to 0'
                      % (id_name, name, gap_method))
        parameters[name] = value

    if gap_method == GAP_METHOD_ESRF_EXP:
        amplitudes, decays = esrf_exp_amplitudes_and_decays(parameters)
        if len(amplitudes) == 0:
            print('Warning: "%s": the esrf-exp coefficients are all zero, the field will be zero' % id_name)
        else:
            given = [parameters["A%d" % (i + 1)] for i in range(ESRF_EXP_MAX_COEFFICIENTS)]
            while given and given[-1] == 0: given.pop()
            if len(given) % 2:
                print('Warning: "%s": esrf-exp got %d coefficients, which is odd; A%d cannot be paired '
                      'and is ignored (%d harmonic(s) used)'
                      % (id_name, len(given), len(given), len(amplitudes)))

    return parameters


def create_id_entry(id_name, id_period_mm, number_of_periods,
                    id_minimum_gap_mm=DEFAULT_MINIMUM_GAP_MM,
                    gap_method=DEFAULT_GAP_METHOD, gap_params=None, device_type=None,
                    **documentation):
    """Build a single entry of the ID database (periods and gaps in mm)."""
    gap_params = normalize_gap_parameters(gap_method, gap_params or {}, id_period_mm, id_name)

    if device_type is None: device_type = "wiggler" if "W" in id_name else "undulator"

    id_period = 1e-3 * id_period_mm

    entry = {"id_name"          : id_name,
             "label"            : id_name,
             "device_type"      : device_type,
             "id_period"        : id_period,
             "id_period_mm"     : id_period_mm,
             "number_of_periods": number_of_periods,
             "id_length"        : number_of_periods * id_period,
             "id_minimum_gap_mm": id_minimum_gap_mm,
             "gap_method"       : gap_method,
             "gap_params"       : gap_params,
             "Kmax"             : K_from_gap(id_minimum_gap_mm, gap_method, gap_params),
             }
    entry.update(documentation)

    return entry


def id_entry_from_yaml(item):
    """Convert one item of the yaml file into a database entry."""
    return create_id_entry(
        id_name           = str(item["name"]),
        id_period_mm      = float(item["period_length"]),
        number_of_periods = float(item["periods"]),
        id_minimum_gap_mm = to_float(item.get("minimum_gap", None), DEFAULT_MINIMUM_GAP_MM),
        gap_method        = str(item.get("gap_method", DEFAULT_GAP_METHOD)),
        gap_params        = item.get("gap_params", None),
        device_type       = item.get("device_type", None),
        ring              = str(item.get("ring", "")),
        beamline_name     = str(item.get("beamline_name", "")),
        date              = str(item.get("date", "")),
        reference1        = str(item.get("reference1", "")),
        reference2        = str(item.get("reference2", "")),
        reference3        = str(item.get("reference3", "")),
        comment           = str(item.get("comment", "")),
        )


def parse_id_database_yaml(text, location=""):
    """Parse the yaml ID database and return {id_name: {parameters}}."""
    import yaml

    items = yaml.safe_load(text)[YAML_ID_ROOT_KEY]

    database = {}
    for item in items:
        try:
            entry = id_entry_from_yaml(item)
        except Exception as e:
            print("Error in ID database %s: %s" % (location, e))
            continue

        if entry["id_name"] in database:
            print("Warning: duplicated id_name in %s: %s (keeping the first one)"
                  % (location, entry["id_name"]))
            continue

        database[entry["id_name"]] = entry

    return database


#
# Storage ring database
#
# The database is a dictionary {name: {parameters}}. "name" is the unique
# identifier of the storage ring (or of one of its operation modes) and is used
# as key everywhere in this widget. Each entry holds, in the units of syned:
#     name               (str)   unique identifier, e.g. "PETRA III 5m"
#     energy_in_GeV      (float) [GeV]
#     energy_spread      (float) relative
#     current            (float) [A]
#     number_of_bunches  (float)
#     sigma_h/v          (float) beam size [m]
#     sigma_p_h/v        (float) beam divergence [rad]
#     emittance_h/v      (float) [m.rad]
#     beta_h/v           (float) [m]
#     alpha_h/v          (float)
#     eta_h/v            (float) [m]
#     etap_h/v           (float)
#     moment_xx, moment_xxp, moment_xpxp    (float)
#     moment_yy, moment_yyp, moment_ypyp    (float)
#     date, reference1..3, comment          (str) documentation only
#
# See the header of the yaml file for the input units and for which of the
# quantities are mandatory.
#

STORAGE_RING_NONE_LABEL = "<None>"  # first entry of the combo box: use the values typed by the user

STORAGE_RING_FILTER_KEYWORD = "PETRA"  # keyword of the "Show only ..." checkbox of the combo box

YAML_ROOT_KEY = "SRs"  # top level key of the yaml file holding the list of storage rings


SIGNIFICANT_DIGITS = 7  # used to round the values written into the GUI fields


def round_significant(value, digits=SIGNIFICANT_DIGITS):
    """Round to a number of significant digits.

    Unlike numpy.round(value, decimals) this works over the whole range of the
    quantities used here, from emittances (~1e-11) to beta functions (~1e0):
    rounding 1.008e-11 to 4 decimals would give 0.
    """
    if value is None: return None
    # always return a plain float: numpy scalars do not belong in an Orange Setting
    if value == 0 or not numpy.isfinite(value): return float(value)
    return float("%.*g" % (digits, value))


def twiss_to_moments(emittance, alpha, beta, eta, etap, energy_spread):
    """2nd moments <u u>, <u u'>, <u' u'> of one plane from its Twiss parameters."""
    gamma_twiss = (1.0 + alpha ** 2) / beta

    uu   = beta * emittance + (eta * energy_spread) ** 2
    uup  = -alpha * emittance + eta * etap * energy_spread ** 2
    upup = gamma_twiss * emittance + (etap * energy_spread) ** 2

    return uu, uup, upup


def moments_to_twiss(uu, uup, upup):
    """Twiss parameters of one plane from its 2nd moments, assuming no dispersion."""
    emittance = numpy.sqrt(max(uu * upup - uup ** 2, 0.0))
    if emittance == 0: return 0.0, 0.0, 0.0

    return emittance, -uup / emittance + 0.0, uu / emittance  # emittance, alpha, beta (avoid -0.0)


def create_storage_ring_entry(name, energy_in_GeV, energy_spread, current,
                              number_of_bunches=0.0,
                              sigma_h=None, sigma_v=None, sigma_p_h=None, sigma_p_v=None,
                              emittance_h=None, emittance_v=None,
                              beta_h=None, beta_v=None, alpha_h=0.0, alpha_v=0.0,
                              eta_h=0.0, eta_v=0.0, etap_h=0.0, etap_v=0.0,
                              **documentation):
    """Build one entry of the storage ring database, in syned units.

    The beam is defined either by its sizes and divergences or by its Twiss
    parameters; the missing set is derived here so that all the descriptions
    (2nd moments, size/divergence, Twiss) of the entry are equivalent.
    """
    entry = {"name"             : name,
             "energy_in_GeV"    : energy_in_GeV,
             "energy_spread"    : energy_spread,
             "current"          : current,
             "number_of_bunches": number_of_bunches,
             }
    entry.update(documentation)

    for plane, sigma, sigma_p, emittance, beta, alpha, eta, etap, moments in (
            ("h", sigma_h, sigma_p_h, emittance_h, beta_h, alpha_h, eta_h, etap_h, ("xx", "xxp", "xpxp")),
            ("v", sigma_v, sigma_p_v, emittance_v, beta_v, alpha_v, eta_v, etap_v, ("yy", "yyp", "ypyp"))):

        if emittance is not None and beta is not None:  # Twiss given: derive moments and sizes
            uu, uup, upup = twiss_to_moments(emittance, alpha, beta, eta, etap, energy_spread)
            sigma, sigma_p = numpy.sqrt(uu), numpy.sqrt(upup)
        elif sigma is not None and sigma_p is not None:  # sizes given: no dispersion, no correlation
            uu, uup, upup = sigma ** 2, 0.0, sigma_p ** 2
            emittance, alpha, beta = moments_to_twiss(uu, uup, upup)
            eta, etap = 0.0, 0.0
        else:
            raise ValueError('Storage ring "%s": give either the sizes and divergences '
                             'or the emittances and beta functions of the %s plane'
                             % (name, "horizontal" if plane == "h" else "vertical"))

        entry["sigma_" + plane]     = sigma
        entry["sigma_p_" + plane]   = sigma_p
        entry["emittance_" + plane] = emittance
        entry["beta_" + plane]      = beta
        entry["alpha_" + plane]     = alpha
        entry["eta_" + plane]       = eta
        entry["etap_" + plane]      = etap
        for key, value in zip(moments, (uu, uup, upup)): entry["moment_" + key] = value

    return entry


def storage_ring_entry_from_yaml(item):
    """Convert one item of the yaml file (in its own units) into a database entry."""
    get = lambda key, default=None: (default if item.get(key, None) is None else float(item[key]))
    scale = lambda key, factor, default=None: (default if get(key) is None else factor * get(key))

    return create_storage_ring_entry(
        name              = str(item["name"]),
        energy_in_GeV     = get("energy"),
        energy_spread     = 1e-2 * get("energy_spread"),   # % -> relative
        current           = 1e-3 * get("current"),         # mA -> A
        number_of_bunches = get("number_of_bunches", 0.0),
        sigma_h           = scale("beamsize_hor", 1e-6),   # um -> m
        sigma_v           = scale("beamsize_ver", 1e-6),
        sigma_p_h         = scale("divergence_hor", 1e-6), # urad -> rad
        sigma_p_v         = scale("divergence_ver", 1e-6),
        emittance_h       = scale("emittance_hor", 1e-12), # pm.rad -> m.rad
        emittance_v       = scale("emittance_ver", 1e-12),
        beta_h            = get("beta_hor"),
        beta_v            = get("beta_ver"),
        alpha_h           = get("alpha_hor", 0.0),
        alpha_v           = get("alpha_ver", 0.0),
        eta_h             = get("eta_hor", 0.0),
        eta_v             = get("eta_ver", 0.0),
        etap_h            = get("etap_hor", 0.0),
        etap_v            = get("etap_ver", 0.0),
        date              = str(item.get("date", "")),
        reference1        = str(item.get("reference1", "")),
        reference2        = str(item.get("reference2", "")),
        reference3        = str(item.get("reference3", "")),
        comment           = str(item.get("comment", "")),
        )


def parse_storage_rings_yaml(text, location=""):
    """Parse the yaml storage ring database and return {name: {parameters}}."""
    import yaml

    items = yaml.safe_load(text)[YAML_ROOT_KEY]

    database = {}
    for item in items:
        try:
            entry = storage_ring_entry_from_yaml(item)
        except Exception as e:
            print("Error in storage ring database %s: %s" % (location, e))
            continue

        if entry["name"] in database:
            print("Warning: duplicated storage ring name in %s: %s (keeping the first one)"
                  % (location, entry["name"]))
            continue

        database[entry["name"]] = entry

    return database


#
# Where the yaml databases come from
#
# The parameters change more often than the package is released, so the files are
# fetched from the web and the copy shipped with the package is only a fallback.
# "Auto" tries the sources in the order of DATA_SOURCE_PRIORITY; choosing one
# explicitly uses that source alone, so that a failure is reported and not hidden
# behind a silent fallback to possibly outdated values.
#

ID_DATABASE_FILENAME = "IDs.yaml"
STORAGE_RING_DATABASE_FILENAME = "SRs.yaml"

DATA_SOURCE_AUTO = "Auto (try in order)"
DATA_SOURCE_GITHUB = "GitHub"
DATA_SOURCE_DESY = "DESY"
DATA_SOURCE_LOCAL = "local copy in the package"

DATA_SOURCES = [DATA_SOURCE_AUTO, DATA_SOURCE_GITHUB, DATA_SOURCE_DESY, DATA_SOURCE_LOCAL]
DATA_SOURCE_PRIORITY = [DATA_SOURCE_GITHUB, DATA_SOURCE_DESY, DATA_SOURCE_LOCAL]

DATA_SOURCE_URLS = {
    DATA_SOURCE_GITHUB: "https://raw.githubusercontent.com/martinseyrich/sr-params/refs/heads/main/",
    DATA_SOURCE_DESY  : "https://desy.de/~seyrichm/sr-params/",
    }

LOCAL_DATA_PACKAGE = "orangecontrib.petra.syned.data"

DATA_DOWNLOAD_TIMEOUT = 10  # seconds, so that a slow network cannot hang the widget


def data_file_location(source, filename):
    """Full url or path of a database file for a given source."""
    if source == DATA_SOURCE_LOCAL:
        return os.path.join(resources.package_dirname(LOCAL_DATA_PACKAGE), filename)

    return DATA_SOURCE_URLS[source] + filename


def read_data_file(source, filename):
    """Text of a database file, from the web or from the package."""
    location = data_file_location(source, filename)

    if source == DATA_SOURCE_LOCAL:
        with open(location, 'r', encoding='utf-8') as f: return f.read(), location

    with urlopen(location, timeout=DATA_DOWNLOAD_TIMEOUT) as u: return u.read().decode('utf-8'), location


def describe_data_failure(source, filename, error):
    """One readable line instead of a urllib traceback."""
    location = data_file_location(source, filename)

    if isinstance(error, HTTPError):  return "%s returned HTTP %s" % (location, error.code)
    if isinstance(error, URLError):   return "%s could not be reached" % location
    if isinstance(error, OSError):    return "%s could not be read (%s)" % (location, error.strerror or error)

    # a parse error can be many lines long: keep one line for the summary
    first_line = str(error).split("\n")[0].strip()
    if len(first_line) > 90: first_line = first_line[:87] + "..."

    return "%s could not be used (%s)" % (location, first_line)


def load_database(filename, source, parse):
    """Load one yaml database.

    Returns (database, location used, source used, list of short failure lines).
    Network problems are expected here - the whole point of the fallback - so they
    are reported as a single line, never as a traceback.
    """
    try:
        import yaml  # noqa: F401  checked once here, the parsers assume it is there
    except ImportError:
        return {}, "not available", None, ["PyYAML is not installed (pip install pyyaml)"]

    sources = DATA_SOURCE_PRIORITY if source == DATA_SOURCE_AUTO else [source]

    failures = []
    for candidate in sources:
        try:
            text, location = read_data_file(candidate, filename)
            database = parse(text, location)
            if len(database) > 0:
                if failures:
                    print("%s: %s. Using %s instead." % (filename, "; ".join(failures), candidate))
                return database, location, candidate, failures
            failures.append("%s holds no usable entry" % location)
        except Exception as e:
            failures.append(describe_data_failure(candidate, filename, e))
            # a network or missing file is expected and already summarised; anything
            # else means the file itself is broken, which is worth the full detail
            if not isinstance(e, OSError): print("Detail for %s:\n%s" % (filename, e))

    print("%s could not be read from any source: %s" % (filename, "; ".join(failures)))

    return {}, "not available", None, failures


class OWEBS(OWWidget):
    name = "PETRA IV ID Light Source"
    description = "Syned: PETRA IV ID Light Source"
    icon = "icons/python_script_piv_small.png"
    priority = 1

    maintainer = "Martin Seyrich"
    maintainer_email = "martin.seyrich(@at@)desy.de"
    category = "PETRA IV Syned Light Sources"
    keywords = ["data", "file", "load", "read"]

    class Outputs:
        # auto_summary=False: syned has no "summarize" function registered for
        # Beamline, and this widget does not use the status bar summary anyway
        SynedData = Output("SynedData", Beamline, auto_summary=False)

    want_main_area = 1

    MAX_WIDTH = 1320
    MAX_HEIGHT = 790  # fits a 1080p screen: min(available_height * 0.95, MAX_HEIGHT)

    IMAGE_WIDTH = 860
    IMAGE_HEIGHT = MAX_HEIGHT - 55

    CONTROL_AREA_WIDTH = 450
    # the control area is inside a scroll area: anything above the height of its
    # viewport (the window minus the button row, the status bar and the margins,
    # i.e. about 110 px) shows a scroll bar even if the content itself fits
    TABS_AREA_HEIGHT = MAX_HEIGHT - 110

    electron_energy_in_GeV = Setting(6.0)
    electron_energy_spread = Setting(0.001)
    ring_current = Setting(0.2)
    number_of_bunches = Setting(0.0)

    moment_xx = Setting(0.0)
    moment_xxp = Setting(0.0)
    moment_xpxp = Setting(0.0)
    moment_yy = Setting(0.0)
    moment_yyp = Setting(0.0)
    moment_ypyp = Setting(0.0)

    electron_beam_size_h = Setting(0.0)
    electron_beam_divergence_h = Setting(0.0)
    electron_beam_size_v = Setting(0.0)
    electron_beam_divergence_v = Setting(0.0)

    electron_beam_emittance_h = Setting(0.0)
    electron_beam_emittance_v = Setting(0.0)
    electron_beam_beta_h = Setting(0.0)
    electron_beam_beta_v = Setting(0.0)
    electron_beam_alpha_h = Setting(0.0)
    electron_beam_alpha_v = Setting(0.0)
    electron_beam_eta_h = Setting(0.0)
    electron_beam_eta_v = Setting(0.0)
    electron_beam_etap_h = Setting(0.0)
    electron_beam_etap_v = Setting(0.0)

    type_of_properties = Setting(1)

    auto_energy = Setting(0.0)
    auto_harmonic_number = Setting(1)

    K_horizontal = Setting(0.5)
    K_vertical = Setting(0.5)
    period_length = Setting(0.018)
    number_of_periods = Setting(10)

    data_source_index = Setting(0)     # index into DATA_SOURCES, 0 = Auto

    ebs_id_index = Setting(0)          # position in the combo box, depends on the database
    ebs_id_name = Setting("")          # unique identifier of the selected device, "" = <None>
    storage_ring_index = Setting(0)   # position in the combo box, depends on the filter
    storage_ring_name = Setting("")    # unique identifier of the selected ring, "" = <None>
    show_only_filtered_storage_rings = Setting(0)
    gap_mm = Setting(0.0)

    gap_min = Setting(5.0)
    gap_max = Setting(30.0)
    harmonic_max = Setting(3)

    # the a_i fields of the "Gap parametrization" box. Which parameter each one
    # holds depends on the selected method, see GAP_METHODS
    a0 = Setting("3.2077")
    a1 = Setting("0.0")
    a2 = Setting("0.9944")
    a3 = Setting("1.0771")
    a4 = Setting("1.0")
    a5 = Setting("1.1184")
    a6 = Setting("18.0")
    # gap method of the selected device: set from the database, not editable
    gap_method = Setting(DEFAULT_GAP_METHOD)

    pow_dens_screen = Setting(30.0)

    # location the databases were actually read from, filled in by the loaders
    data_url = "not loaded"
    storage_ring_url = "not loaded"

    data_dict = {}          # {id_name: {parameters}}, see "ID database" above
    storage_ring_dict = {}  # {name: {parameters}}, see "Storage ring database" above

    def __init__(self):

        self.load_id_database()
        self.load_storage_ring_database()

        # the databases can change under us now that they are fetched from the web,
        # so the selections are restored by name, not by position
        self.ebs_id_index = self.get_id_index(self.ebs_id_name)
        self.storage_ring_index = self.get_storage_ring_index(self.storage_ring_name)

        self.runaction = OWAction("Send Data", self)
        self.runaction.triggered.connect(self.send_data)
        self.addAction(self.runaction)

        button_box = oasysgui.widgetBox(self.controlArea, "", addSpace=False, orientation="horizontal")

        button = gui.button(button_box, self, "Send Data", callback=self.send_data)
        font = QFont(button.font())
        font.setBold(True)
        button.setFont(font)
        palette = QPalette(button.palette())  # make a copy of the palette
        palette.setColor(QPalette.ButtonText, QColor('Dark Blue'))
        button.setPalette(palette)  # assign new palette
        button.setFixedHeight(45)

        button = gui.button(button_box, self, "Reset Fields", callback=self.callResetSettings)
        font = QFont(button.font())
        font.setItalic(True)
        button.setFont(font)
        palette = QPalette(button.palette())  # make a copy of the palette
        palette.setColor(QPalette.ButtonText, QColor('Dark Red'))
        button.setPalette(palette)  # assign new palette
        button.setFixedHeight(45)
        button.setFixedWidth(150)

        gui.separator(self.controlArea)

        geom = QApplication.primaryScreen().availableGeometry()
        self.setGeometry(QRect(round(geom.width() * 0.05),
                               round(geom.height() * 0.05),
                               round(min(geom.width() * 0.98, self.MAX_WIDTH)),
                               round(min(geom.height() * 0.95, self.MAX_HEIGHT))))

        self.setMaximumHeight(self.geometry().height())
        self.setMaximumWidth(self.geometry().width())

        self.controlArea.setFixedWidth(self.CONTROL_AREA_WIDTH)

        self.tabs_setting = oasysgui.tabWidget(self.controlArea)
        self.tabs_setting.setFixedHeight(self.TABS_AREA_HEIGHT)
        self.tabs_setting.setFixedWidth(self.CONTROL_AREA_WIDTH - 5)

        self.tab_sou = oasysgui.createTabPage(self.tabs_setting, "Light Source Setting")

        self.id_combo = gui.comboBox(self.tab_sou, self, "ebs_id_index", label="Load ID parameters from database list: ",
                     labelWidth=350,
                     items=self.get_id_list(), callback=self.set_id, sendSelectedValue=False, orientation="horizontal")

        self.electron_beam_box = oasysgui.widgetBox(self.tab_sou, "Electron Beam/Machine Parameters", addSpace=False,
                                                    orientation="vertical")

        self.storage_ring_combo = gui.comboBox(self.electron_beam_box, self, "storage_ring_index",
                                               label="Load parameters from storage ring database: ", labelWidth=350,
                                               items=self.get_storage_ring_list(), callback=self.set_storage_ring,
                                               sendSelectedValue=False, orientation="horizontal")

        # the checkbox is pushed to the right, so that it sits under the combo box it filters
        storage_ring_filter_box = oasysgui.widgetBox(self.electron_beam_box, "", addSpace=False,
                                                     orientation="horizontal")
        storage_ring_filter_box.layout().addStretch()
        gui.checkBox(storage_ring_filter_box, self, "show_only_filtered_storage_rings",
                     "Show only %s" % STORAGE_RING_FILTER_KEYWORD,
                     callback=self.set_storage_ring_filter)

        oasysgui.lineEdit(self.electron_beam_box, self, "electron_energy_in_GeV", "Energy [GeV]", labelWidth=260,
                          valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.electron_beam_box, self, "electron_energy_spread", "Energy Spread", labelWidth=260,
                          valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.electron_beam_box, self, "ring_current", "Ring Current [A]", labelWidth=260,
                          valueType=float, orientation="horizontal", callback=self.update)

        gui.comboBox(self.electron_beam_box, self, "type_of_properties", label="Electron Beam Properties",
                     labelWidth=350,
                     items=["From 2nd Moments", "From Size/Divergence", "From Twiss parameters", "Zero emittance"],
                     callback=self.update_electron_beam,
                     sendSelectedValue=False, orientation="horizontal")

        self.left_box_2_1 = oasysgui.widgetBox(self.electron_beam_box, "", addSpace=False, orientation="vertical",
                                               height=163)
        tmp0 = oasysgui.widgetBox(self.left_box_2_1, "", addSpace=False, orientation="horizontal")
        tmp1 = oasysgui.widgetBox(tmp0, "", addSpace=False, orientation="vertical")
        tmp2 = oasysgui.widgetBox(tmp0, "", addSpace=False, orientation="vertical")

        oasysgui.lineEdit(tmp1, self, "moment_xx", "<x x>   [m^2]", labelWidth=100, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(tmp1, self, "moment_xxp", "<x x'>  [m.rad]", labelWidth=100, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(tmp1, self, "moment_xpxp", "<x' x'> [rad^2]", labelWidth=100, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(tmp2, self, "moment_yy", "<y y>   [m^2]", labelWidth=100, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(tmp2, self, "moment_yyp", "<y y'>  [m.rad]", labelWidth=100, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(tmp2, self, "moment_ypyp", "<y' y'> [rad^2]", labelWidth=100, valueType=float,
                          orientation="horizontal", callback=self.update)
        gui.separator(self.left_box_2_1)
        lbl = oasysgui.widgetLabel(self.left_box_2_1, "Note: 2nd Moments do not include dispersion")
        lbl.setStyleSheet("color: darkblue; font-weight: bold;")

        self.left_box_2_2 = oasysgui.widgetBox(self.electron_beam_box, "", addSpace=False, orientation="vertical",
                                               height=163)

        oasysgui.lineEdit(self.left_box_2_2, self, "electron_beam_size_h", "Horizontal Beam Size \u03c3x [m]",
                          labelWidth=260, valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_2, self, "electron_beam_size_v", "Vertical Beam Size \u03c3y [m]",
                          labelWidth=260, valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_2, self, "electron_beam_divergence_h",
                          "Horizontal Beam Divergence \u03c3'x [rad]", labelWidth=260, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_2, self, "electron_beam_divergence_v",
                          "Vertical Beam Divergence \u03c3'y [rad]", labelWidth=260, valueType=float,
                          orientation="horizontal", callback=self.update)
        gui.separator(self.left_box_2_2)
        lbl = oasysgui.widgetLabel(self.left_box_2_2, "Note: Size/Divergence do not include dispersion")
        lbl.setStyleSheet("color: darkblue; font-weight: bold;")

        self.left_box_2_3 = oasysgui.widgetBox(self.electron_beam_box, "", addSpace=False, orientation="horizontal",
                                               height=163)
        self.left_box_2_3_l = oasysgui.widgetBox(self.left_box_2_3, "", addSpace=False, orientation="vertical")
        self.left_box_2_3_r = oasysgui.widgetBox(self.left_box_2_3, "", addSpace=False, orientation="vertical")
        oasysgui.lineEdit(self.left_box_2_3_l, self, "electron_beam_emittance_h", "\u03B5x [m.rad]", labelWidth=75,
                          valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_l, self, "electron_beam_alpha_h", "\u03B1x", labelWidth=75, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_l, self, "electron_beam_beta_h", "\u03B2x [m]", labelWidth=75,
                          valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_l, self, "electron_beam_eta_h", "\u03B7x", labelWidth=75, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_l, self, "electron_beam_etap_h", "\u03B7'x", labelWidth=75, valueType=float,
                          orientation="horizontal", callback=self.update)

        oasysgui.lineEdit(self.left_box_2_3_r, self, "electron_beam_emittance_v", "\u03B5y [m.rad]", labelWidth=75,
                          valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_r, self, "electron_beam_alpha_v", "\u03B1y", labelWidth=75, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_r, self, "electron_beam_beta_v", "\u03B2y [m]", labelWidth=75,
                          valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_r, self, "electron_beam_eta_v", "\u03B7y", labelWidth=75, valueType=float,
                          orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(self.left_box_2_3_r, self, "electron_beam_etap_v", "\u03B7'y", labelWidth=75, valueType=float,
                          orientation="horizontal", callback=self.update)

        gui.rubber(self.controlArea)

        ###################

        left_box_1 = oasysgui.widgetBox(self.tab_sou, "ID Parameters", addSpace=True, orientation="vertical")

        oasysgui.lineEdit(left_box_1, self, "period_length", "Period Length [m]", labelWidth=260,
                          valueType=float, orientation="horizontal", callback=self.update)
        oasysgui.lineEdit(left_box_1, self, "number_of_periods", "Number of Periods", labelWidth=260,
                          valueType=float, orientation="horizontal", callback=self.update)

        left_box_1 = oasysgui.widgetBox(self.tab_sou, "Setting", addSpace=True, orientation="vertical")

        oasysgui.lineEdit(left_box_1, self, "K_vertical", "Vertical K", labelWidth=260,
                          valueType=float, orientation="horizontal", callback=self.set_K)

        oasysgui.lineEdit(left_box_1, self, "gap_mm", "Undulator Gap [mm]",
                          labelWidth=250, valueType=float, orientation="horizontal",
                          callback=self.set_gap)

        left_box_2 = oasysgui.widgetBox(left_box_1, "", addSpace=False, orientation="vertical")
        oasysgui.lineEdit(left_box_2, self, "auto_energy", "Photon Energy [eV]",
                          labelWidth=250, valueType=float, orientation="horizontal",
                          callback=self.auto_set_undulator_V)
        oasysgui.lineEdit(left_box_2, self, "auto_harmonic_number", "Harmonic",
                          labelWidth=250, valueType=int, orientation="horizontal",
                          callback=self.auto_set_undulator_V)

        ####################################################

        tab_util = oasysgui.createTabPage(self.tabs_setting, "Settings")

        left_box_0 = oasysgui.widgetBox(tab_util, "Advanced settings",
                                        addSpace=False, orientation="vertical")

        oasysgui.lineEdit(left_box_0, self, "gap_min", "minimum gap",
                          labelWidth=260, valueType=float, orientation="horizontal",
                          callback=self.update)

        oasysgui.lineEdit(left_box_0, self, "gap_max", "maximum gap (for plots)",
                          labelWidth=260, valueType=float, orientation="horizontal",
                          callback=self.update)

        oasysgui.lineEdit(left_box_0, self, "harmonic_max", "maximum harmonic (for plots)",
                          labelWidth=260, valueType=int, orientation="horizontal",
                          callback=self.update)

        left_box_00 = oasysgui.widgetBox(left_box_0, "Gap parametrization", addSpace=False, orientation="vertical")

        # the method comes from the database entry of the device: showing it as a
        # label instead of a combo box prevents mixing it with another method's parameters
        self.gap_method_label = oasysgui.widgetLabel(left_box_00, "")
        self.gap_method_label.setStyleSheet("font-weight: bold;")

        # the labels of the parameter fields depend on the method, so they are kept
        # to be renamed and shown/hidden by update_gap_parametrization_box()
        self.gap_parameter_boxes = []
        self.gap_parameter_labels = []
        for i in range(N_GAP_PARAMETERS):
            parameter_box = oasysgui.widgetBox(left_box_00, "", addSpace=False, orientation="horizontal")
            parameter_label = oasysgui.widgetLabel(parameter_box, "")
            parameter_label.setFixedWidth(260)
            oasysgui.lineEdit(parameter_box, self, "a%d" % i, label=None, valueType=str,
                              orientation="horizontal", callback=self.set_K)

            self.gap_parameter_boxes.append(parameter_box)
            self.gap_parameter_labels.append(parameter_label)

        oasysgui.lineEdit(left_box_0, self, "pow_dens_screen", "Distance to power density screen (m)",
                          labelWidth=260, valueType=float, orientation="horizontal",
                          callback=self.update)

        database_box = oasysgui.widgetBox(tab_util, "Databases", addSpace=True, orientation="vertical")

        gui.comboBox(database_box, self, "data_source_index", label="Read the parameter files from",
                     labelWidth=200, items=DATA_SOURCES, callback=self.set_data_source,
                     sendSelectedValue=False, orientation="horizontal")

        gui.button(database_box, self, "Reload now", callback=self.set_data_source, width=120)

        self.data_source_label = oasysgui.widgetLabel(database_box, "")
        self.data_source_label.setWordWrap(True)

        self.initializeTabs()

        self.populate_settings_after_setting_K()
        self.update_data_source_status()
        self.set_visible()
        self.update()

    #
    # access to the ID database
    #
    def get_id_list(self):
        # labels shown in the combo box. <None> is added at the beginning
        return [NONE_LABEL] + [entry["label"] for entry in self.data_dict.values()]

    def get_id_names(self):
        # database keys in combo box order. None (i.e. no ID selected) is added at the beginning
        return [None] + list(self.data_dict.keys())

    def current_id_name(self):
        # unique identifier of the selected ID, or None
        id_names = self.get_id_names()
        if 0 <= self.ebs_id_index < len(id_names): return id_names[self.ebs_id_index]
        return None

    def current_id(self):
        # parameters dictionary of the selected ID, or None
        id_name = self.current_id_name()
        return None if id_name is None else self.data_dict[id_name]

    def current_id_label(self):
        entry = self.current_id()
        return NONE_LABEL if entry is None else entry["label"]

    #
    # access to the gap parametrization fields a0, a1, ... of the GUI
    #
    #
    # access to the gap parametrization: the method and the a_i fields of the GUI
    #
    def current_gap_method(self):
        return self.gap_method if self.gap_method in GAP_METHODS else DEFAULT_GAP_METHOD

    def get_gap_parameter_names(self):
        return gap_method_parameter_names(self.current_gap_method())

    def get_gap_parameters(self):
        # {parameter name: value} of the selected method, read from the a_i fields
        return {name: to_float(getattr(self, "a%d" % i), 0.0)
                for i, name in enumerate(self.get_gap_parameter_names())}

    def set_gap_parameters(self, gap_method, gap_params):
        self.gap_method = gap_method if gap_method in GAP_METHODS else DEFAULT_GAP_METHOD

        names = self.get_gap_parameter_names()
        for i in range(N_GAP_PARAMETERS):
            setattr(self, "a%d" % i, round_significant(gap_params[names[i]]) if i < len(names) else '')

    def update_gap_parametrization_box(self):
        """Show one field per parameter of the method of the selected device."""
        names = self.get_gap_parameter_names()

        self.gap_method_label.setText("Method: %s" % self.current_gap_method())

        for i in range(N_GAP_PARAMETERS):
            visible = i < len(names)
            self.gap_parameter_boxes[i].setVisible(visible)
            if visible: self.gap_parameter_labels[i].setText(names[i])

    def titles(self):
        return ["K vs Gap", "B vs Gap", "Gap vs resonance energy", "Power vs Gap",
                "Power density peak at screen vs Gap"]

    def xtitles(self):
        return ['Gap [mm]'] * len(self.titles())

    def ytitles(self):
        return ['K', 'B [T]', 'Photon energy [eV]', 'Power [W]',
                'Power density peak at %2d m [W/mm$^2$]' % (self.pow_dens_screen)]

    def initializeTabs(self):
        self.tabs = oasysgui.tabWidget(self.mainArea)

        self.tab = [oasysgui.createTabPage(self.tabs, "Info", ),
                    oasysgui.createTabPage(self.tabs, "K vs Gap"),
                    oasysgui.createTabPage(self.tabs, "B vs Gap"),
                    oasysgui.createTabPage(self.tabs, "Resonance vs Gap"),
                    oasysgui.createTabPage(self.tabs, "Power vs Gap"),
                    oasysgui.createTabPage(self.tabs, "Pow_dens_peak vs Gap"),
                    oasysgui.createTabPage(self.tabs, "Script")
                    ]

        for tab in self.tab:
            tab.setFixedHeight(self.IMAGE_HEIGHT)
            tab.setFixedWidth(self.IMAGE_WIDTH)

        # info widget. Its content is aligned with spaces and "=" rules, so it only
        # lines up in a monospaced font (the default one is proportional)
        self.info_id = oasysgui.textArea(height=self.IMAGE_HEIGHT - 5, width=self.IMAGE_WIDTH - 5)
        info_font = QFont("Courier New")
        info_font.setPointSize(11)
        info_font.setStyleHint(getattr(QFont, "StyleHint", QFont).Monospace)  # Qt6 nests the enum, Qt5 does not
        self.info_id.setFont(info_font)
        profile_box = oasysgui.widgetBox(self.tab[0], "", addSpace=True, orientation="horizontal",
                                         height=self.IMAGE_HEIGHT, width=self.IMAGE_WIDTH - 5)
        profile_box.layout().addWidget(self.info_id)

        # plot widgets
        n_plots = len(self.titles())
        self.plot_canvas = [None] * (1 + n_plots)

        for i in range(n_plots):
            self.plot_canvas[i] = oasysgui.plotWindow(roi=False, control=False, position=True)
            self.plot_canvas[i].setDefaultPlotLines(True)
            # self.plot_canvas[i].setActiveCurveColor(color='blue')
            self.plot_canvas[i].setGraphXLabel(self.xtitles()[i])
            self.plot_canvas[i].setGraphYLabel(self.ytitles()[i])
            self.plot_canvas[i].setGraphTitle(self.titles()[i])
            self.plot_canvas[i].setInteractiveMode(mode='zoom')

        for index in range(0, 5):
            self.tab[index + 1].layout().addWidget(self.plot_canvas[index])

        # script widget
        self.python_script = PythonScript()
        self.python_script.code_area.setFixedHeight(400)
        script_box = gui.widgetBox(self.tab[6], "Python script", addSpace=True, orientation="horizontal")
        script_box.layout().addWidget(self.python_script)

        self.tabs.setCurrentIndex(1)

    def check_magnetic_structure(self):
        congruence.checkPositiveNumber(self.K_horizontal, "Horizontal K")
        congruence.checkPositiveNumber(self.K_vertical, "Vertical K")
        congruence.checkStrictlyPositiveNumber(self.period_length, "Period Length")
        congruence.checkStrictlyPositiveNumber(self.number_of_periods, "Number of Periods")

    #
    # access to the storage ring database
    #
    def get_storage_ring_names(self):
        # database keys, filtered by the "Show only ..." checkbox. The filter is
        # only a convenience for the combo box: the database always holds them all
        names = list(self.storage_ring_dict.keys())
        if self.show_only_filtered_storage_rings:
            names = [name for name in names if STORAGE_RING_FILTER_KEYWORD.lower() in name.lower()]

        return names

    def get_storage_ring_list(self):
        # labels shown in the combo box. <None> is added at the beginning
        return [STORAGE_RING_NONE_LABEL] + self.get_storage_ring_names()

    def set_storage_ring_filter(self):
        """Rebuild the combo box, keeping the selected ring if the filter still shows it.

        storage_ring_index cannot be used here: the checkbox has already changed
        when this callback runs, so the index refers to the previous list. The
        selection is recovered from storage_ring_name, which the filter never
        touches, so hiding and showing again restores it.
        """
        items = self.get_storage_ring_list()
        index = self.get_storage_ring_index(self.storage_ring_name)

        self.storage_ring_combo.blockSignals(True)
        self.storage_ring_combo.clear()
        for item in items: self.storage_ring_combo.addItem(item)
        self.storage_ring_combo.setCurrentIndex(index)
        self.storage_ring_combo.blockSignals(False)

        self.storage_ring_index = index  # the electron beam fields are left untouched

        self.update()

    def current_storage_ring_name(self):
        names = self.get_storage_ring_list()
        if 0 < self.storage_ring_index < len(names): return names[self.storage_ring_index]
        return None

    def current_storage_ring(self):
        name = self.current_storage_ring_name()
        return None if name is None else self.storage_ring_dict[name]

    def get_storage_ring_index(self, name):
        """Position of a ring in the combo box, 0 (<None>) if it is absent or hidden by the filter."""
        items = self.get_storage_ring_list()
        return items.index(name) if name in items else 0

    def set_storage_ring(self):
        self.storage_ring_name = self.current_storage_ring_name() or ""  # remember across filter changes
        self.set_electron_beam_from_storage_ring()
        self.set_visible()
        self.update()

    def set_electron_beam_from_storage_ring(self):
        """Copy the parameters of the selected storage ring into the GUI fields."""
        entry = self.current_storage_ring()
        if entry is None: return  # <None>: keep the values typed by the user

        # the database keeps the full precision, the GUI fields show rounded values
        value = lambda key: round_significant(entry[key])

        self.electron_energy_in_GeV = value("energy_in_GeV")
        self.electron_energy_spread = value("energy_spread")
        self.ring_current = value("current")
        self.number_of_bunches = entry["number_of_bunches"]

        # the three descriptions are equivalent, so all the fields are filled and
        # the user is free to switch between them
        self.moment_xx = value("moment_xx")
        self.moment_xxp = value("moment_xxp")
        self.moment_xpxp = value("moment_xpxp")
        self.moment_yy = value("moment_yy")
        self.moment_yyp = value("moment_yyp")
        self.moment_ypyp = value("moment_ypyp")

        self.electron_beam_size_h = value("sigma_h")
        self.electron_beam_size_v = value("sigma_v")
        self.electron_beam_divergence_h = value("sigma_p_h")
        self.electron_beam_divergence_v = value("sigma_p_v")

        self.electron_beam_emittance_h = value("emittance_h")
        self.electron_beam_emittance_v = value("emittance_v")
        self.electron_beam_beta_h = value("beta_h")
        self.electron_beam_beta_v = value("beta_v")
        self.electron_beam_alpha_h = value("alpha_h")
        self.electron_beam_alpha_v = value("alpha_v")
        self.electron_beam_eta_h = value("eta_h")
        self.electron_beam_eta_v = value("eta_v")
        self.electron_beam_etap_h = value("etap_h")
        self.electron_beam_etap_v = value("etap_v")

        # dispersion can only be described by the Twiss parameters
        has_dispersion = any(entry[key] != 0.0 for key in ("eta_h", "eta_v", "etap_h", "etap_v"))
        self.type_of_properties = 2 if has_dispersion else 1

    def update_electron_beam(self):
        self.set_visible()
        self.update()

    def update(self):
        self.check_data()
        self.update_info()
        self.update_plots()
        self.update_script()

    def info_parameters(self):
        """The scalar results shown in the Info tab, as formatted strings."""
        syned_electron_beam = self.get_electron_beam()
        syned_undulator = self.get_magnetic_structure()

        gamma = self.gamma()

        info_parameters = {
            "electron_energy_in_GeV": "%g" % self.electron_energy_in_GeV,
            "gamma": "%8.3f" % self.gamma(),
            "ring_current": "%4.3f " % syned_electron_beam.current(),
            "K_horizontal": "%.4f" % syned_undulator.K_horizontal(),
            "K_vertical": "%.4f" % syned_undulator.K_vertical(),
            "period_length": "%g" % syned_undulator.period_length(),
            "number_of_periods": "%g" % syned_undulator.number_of_periods(),
            "undulator_length": "%.4f" % syned_undulator.length(),
            "resonance_energy": "%6.3f" % syned_undulator.resonance_energy(gamma, harmonic=1),
            "resonance_energy3": "%6.3f" % syned_undulator.resonance_energy(gamma, harmonic=3),
            "resonance_energy5": "%6.3f" % syned_undulator.resonance_energy(gamma, harmonic=5),
            "B_horizontal": "%4.2F" % syned_undulator.magnetic_field_horizontal(),
            "B_vertical": "%4.2F" % syned_undulator.magnetic_field_vertical(),
            "cc_1": "%4.2f" % (1e6 * syned_undulator.gaussian_central_cone_aperture(gamma, 1)),
            "cc_3": "%4.2f" % (1e6 * syned_undulator.gaussian_central_cone_aperture(gamma, 3)),
            "cc_5": "%4.2f" % (1e6 * syned_undulator.gaussian_central_cone_aperture(gamma, 5)),
            # "cc_7": "%4.2f" % (self.gaussian_central_cone_aperture(7)*1e6),
            "sigma_rad": "%5.2f" % (1e6 * syned_undulator.get_sigmas_radiation(gamma, harmonic=1)[0]),
            "sigma_rad_prime": "%5.2f" % (1e6 * syned_undulator.get_sigmas_radiation(gamma, harmonic=1)[1]),
            "sigma_rad3": "%5.2f" % (1e6 * syned_undulator.get_sigmas_radiation(gamma, harmonic=3)[0]),
            "sigma_rad_prime3": "%5.2f" % (1e6 * syned_undulator.get_sigmas_radiation(gamma, harmonic=3)[1]),
            "sigma_rad5": "%5.2f" % (1e6 * syned_undulator.get_sigmas_radiation(gamma, harmonic=5)[0]),
            "sigma_rad_prime5": "%5.2f" % (1e6 * syned_undulator.get_sigmas_radiation(gamma, harmonic=5)[1]),
            "first_ring_1": "%5.2f" % (1e6 * syned_undulator.get_resonance_ring(gamma, harmonic=1, ring_order=1)),
            "first_ring_3": "%5.2f" % (1e6 * syned_undulator.get_resonance_ring(gamma, harmonic=3, ring_order=1)),
            "first_ring_5": "%5.2f" % (1e6 * syned_undulator.get_resonance_ring(gamma, harmonic=5, ring_order=1)),
            "Sx": "%5.2f" % (1e6 * syned_undulator.get_photon_sizes_and_divergences(syned_electron_beam)[0]),
            "Sy": "%5.2f" % (1e6 * syned_undulator.get_photon_sizes_and_divergences(syned_electron_beam)[1]),
            "Sxp": "%5.2f" % (1e6 * syned_undulator.get_photon_sizes_and_divergences(syned_electron_beam)[2]),
            "Syp": "%5.2f" % (1e6 * syned_undulator.get_photon_sizes_and_divergences(syned_electron_beam)[3]),
            "und_power": "%5.2f" % syned_undulator.undulator_full_emitted_power(gamma, syned_electron_beam.current()),
            "CF_h": "%4.3f" % syned_undulator.approximated_coherent_fraction_horizontal(syned_electron_beam,
                                                                                        harmonic=1),
            "CF_v": "%4.3f" % syned_undulator.approximated_coherent_fraction_vertical(syned_electron_beam, harmonic=1),
            "CF": "%4.3f" % syned_undulator.approximated_coherent_fraction(syned_electron_beam, harmonic=1),
            "gap": "%4.3f" % self.calculate_gap_from_K(),
        }

        return info_parameters

    def update_info(self):
        # the header and the technical details are not templated, so that names and
        # paths containing braces cannot break the formatting
        # setPlainText, not setText: the latter auto-detects rich text, which would
        # drop the monospaced font and mangle any reference or comment containing "<"
        self.info_id.setPlainText(self.info_header() +
                                  self.info_template().format_map(self.info_parameters()) +
                                  self.info_details())

    #
    # Info tab. The layout follows what a user needs first: which beamline this
    # device belongs to, then the numbers, then the technical details at the end
    #
    INFO_INDENT = " " * 15
    INFO_RULE = "=" * 62

    def info_section(self, title):
        return "\n%s====== %s %s\n" % (self.INFO_INDENT, title, "=" * max(0, 54 - len(title)))

    def info_line(self, text=""):
        return "%s%s\n" % (self.INFO_INDENT, text)

    def info_header(self):
        """Beamline and device identification, shown at the very top."""
        entry = self.current_id()

        txt = "\n" + self.info_line(self.INFO_RULE)
        if entry is None:
            txt += self.info_line("No insertion device selected")
            txt += self.info_line("The values below are the ones set in the widget.")
        else:
            beamline_name = entry.get("beamline_name", "")
            txt += self.info_line(beamline_name if beamline_name else "(no beamline name in the database)")
            device = "Insertion device: %s" % entry["id_name"]
            if entry.get("ring", ""): device += "   (%s)" % entry["ring"]
            txt += self.info_line(device)
        txt += self.info_line(self.INFO_RULE)

        return txt

    def info_details(self):
        """Gap parametrization, storage ring and device data: rarely needed, so last."""
        return self.info_gap_parametrization() + self.info_electron_beam() + self.info_insertion_device()

    def info_provenance(self, entry, database_url):
        """Where an entry of a database comes from: date, references, comment, file."""
        txt = ""
        if entry is not None:
            if entry.get("date", ""): txt += self.info_line("entry created: %s" % entry["date"])
            for key in ("reference1", "reference2", "reference3"):
                if entry.get(key, ""): txt += self.info_line("%s: %s" % (key, entry[key]))
            if entry.get("comment", ""): txt += self.info_line("comment: %s" % entry["comment"])

        return txt + self.info_line("database: %s" % database_url)

    def info_gap_parametrization(self):
        gap_method = self.current_gap_method()

        txt = self.info_section("gap parametrization")
        txt += self.info_line("method: %s" % gap_method)
        for i, name in enumerate(self.get_gap_parameter_names()):
            txt += self.info_line("    %-5s %s" % (name, getattr(self, "a%d" % i)))
        txt += self.info_line()
        txt += self.info_line("Note on calculation:")
        for line in GAP_METHODS[gap_method]["formula"].split("\n"): txt += self.info_line(line)
        txt += self.info_line("with the gap and LU in mm.")

        return txt

    def info_electron_beam(self):
        entry = self.current_storage_ring()

        txt = self.info_section("electron beam")
        txt += self.info_line("storage ring: %s" % (STORAGE_RING_NONE_LABEL if entry is None else entry["name"]))

        if   self.type_of_properties == 0: txt += self.info_line("defined by the 2nd Moments")
        elif self.type_of_properties == 2: txt += self.info_line("defined by the Twiss parameters")
        elif self.type_of_properties == 3: txt += self.info_line("zero emittance")
        else:                              txt += self.info_line("defined by the Size/Divergence")

        if self.type_of_properties != 3:
            txt += self.info_line("sigma x:  %5.2f um"   % (1e6 * self.electron_beam_size_h))
            txt += self.info_line("sigma y:  %5.2f um"   % (1e6 * self.electron_beam_size_v))
            txt += self.info_line("sigma xp: %5.2f urad" % (1e6 * self.electron_beam_divergence_h))
            txt += self.info_line("sigma yp: %5.2f urad" % (1e6 * self.electron_beam_divergence_v))

        txt += self.info_line()
        txt += self.info_provenance(entry, self.storage_ring_url)

        return txt

    def info_insertion_device(self):
        txt = self.info_section("insertion device")
        txt += self.info_provenance(self.current_id(), self.data_url)

        return txt + "\n"

    def info_template(self):
        return """
               ====== input parameters ======================================
               Electron beam energy [GeV]: {electron_energy_in_GeV}
               Electron current:           {ring_current}
               Period Length [m]:          {period_length}
               Number of Periods:          {number_of_periods}
               
               Horizontal K:               {K_horizontal}
               Vertical K:                 {K_vertical}
               Gap in use [mm]:            {gap}
               ==============================================================
               
               Electron beam gamma:                {gamma}
               Undulator Length [m]:               {undulator_length}
               Horizontal Peak Magnetic field [T]: {B_horizontal}
               Vertical Peak Magnetic field [T]:   {B_vertical}
               
               Total power radiated by the undulator [W]: {und_power}
               
               Resonances:
               
               Photon energy [eV]: 
                      for harmonic 1 : {resonance_energy}
                      for harmonic 3 : {resonance_energy3}
                      for harmonic 5 : {resonance_energy5}
               
               Central cone (RMS urad):
                      for harmonic 1 : {cc_1}
                      for harmonic 3 : {cc_3}
                      for harmonic 5 : {cc_5}
               
               First ring at (urad):
                      for harmonic 1 : {first_ring_1}
                      for harmonic 3 : {first_ring_3}
                      for harmonic 5 : {first_ring_5}
               
               Sizes and divergences of radiation :
                   at 1st harmonic: sigma: {sigma_rad} um, sigma': {sigma_rad_prime} urad
                   at 3rd harmonic: sigma: {sigma_rad3} um, sigma': {sigma_rad_prime3} urad
                   at 5th harmonic: sigma: {sigma_rad5} um, sigma': {sigma_rad_prime5} urad
               
               Sizes and divergences of photon source (convolution) at resonance (1st harmonic): :
                   Sx: {Sx} um
                   Sy: {Sy} um,
                   Sx': {Sxp} urad
                   Sy': {Syp} urad
               
               Approximated coherent fraction at 1st harmonic: 
                   Horizontal: {CF_h}
                   Vertical: {CF_v} 
                   Coherent fraction 2D (HxV): {CF} 
               """

    def get_magnetic_structure(self, check_for_wiggler=False):

        if not (check_for_wiggler):
            return Undulator(K_horizontal=self.K_horizontal,
                             K_vertical=self.K_vertical,
                             period_length=self.period_length,
                             number_of_periods=self.number_of_periods)
        else:
            entry = self.current_id()
            if entry is not None and entry["device_type"] == "wiggler":
                return Wiggler(K_horizontal=self.K_horizontal,
                               K_vertical=self.K_vertical,
                               period_length=self.period_length,
                               number_of_periods=self.number_of_periods)
            else:
                return Undulator(K_horizontal=self.K_horizontal,
                                 K_vertical=self.K_vertical,
                                 period_length=self.period_length,
                                 number_of_periods=self.number_of_periods)

    def populate_magnetic_structure(self):
        entry = self.current_id()
        if entry is None: return

        self.K_horizontal = 0.0
        self.K_vertical = numpy.round(entry["Kmax"], 4)
        self.period_length = round_significant(entry["id_period"])
        self.number_of_periods = round_significant(entry["number_of_periods"])

    def populate_gap_parametrization(self):
        entry = self.current_id()
        if entry is None: return

        self.set_gap_parameters(entry["gap_method"], entry["gap_params"])
        self.update_gap_parametrization_box()

    def populate_settings_after_setting_K(self):
        syned_undulator = self.get_magnetic_structure()
        self.auto_energy = numpy.round(syned_undulator.resonance_energy(self.gamma(),
                                                                        harmonic=self.auto_harmonic_number), 3)

        self.gap_mm = numpy.round(self.calculate_gap_from_K(), 3)

    def set_gap(self, which=VERTICAL):
        if self.gap_mm < self.gap_min:
            if ConfirmDialog.confirmed(self, message="Gap is smaller than minimum. Set to minimum?"):
                self.gap_mm = self.gap_min

        if self.gap_mm > self.gap_max:
            if ConfirmDialog.confirmed(self, message="Gap is larger than maximum. Set to maximum?"):
                self.gap_mm = self.gap_max

        if self.gap_mm < self.gap_min:
            raise Exception("Gap is smaller than minimum")

        if self.gap_mm > self.gap_max:
            raise Exception("Gap is larger than maximum")

        K = numpy.round(self.calculate_K_from_gap(), 3)

        if which == VERTICAL:
            self.K_vertical = K
            self.K_horizontal = 0.0

        if which == BOTH:
            Kboth = round(K / numpy.sqrt(2), 6)
            self.K_vertical = Kboth
            self.K_horizontal = Kboth

        if which == HORIZONTAL:
            self.K_horizontal = K
            self.K_vertical = 0.0

        self.populate_settings_after_setting_K()
        self.update()

    def get_id_index(self, id_name):
        """Position of a device in the combo box, 0 (<None>) if it is absent."""
        names = self.get_id_names()
        return names.index(id_name) if id_name in names else 0

    def set_id(self):
        self.ebs_id_name = self.current_id_name() or ""  # survives a database change

        entry = self.current_id()
        if entry is not None:
            self.populate_gap_parametrization()
            self.populate_magnetic_structure()
            self.gap_min = entry["id_minimum_gap_mm"]

        self.populate_settings_after_setting_K()
        self.update()

    def set_K(self):
        self.populate_settings_after_setting_K()
        self.update()

    def auto_set_undulator_V(self):
        self.set_resonance_energy(VERTICAL)

    def auto_set_undulator_H(self):
        self.set_resonance_energy(HORIZONTAL)

    def auto_set_undulator_B(self):
        self.set_resonance_energy(BOTH)

    def set_resonance_energy(self, which=VERTICAL):
        congruence.checkStrictlyPositiveNumber(self.auto_energy, "Set Undulator at Energy")
        congruence.checkStrictlyPositiveNumber(self.auto_harmonic_number, "As Harmonic #")
        congruence.checkStrictlyPositiveNumber(self.electron_energy_in_GeV, "Energy")
        congruence.checkStrictlyPositiveNumber(self.period_length, "Period Length")

        wavelength = self.auto_harmonic_number * m2ev / self.auto_energy
        K = round(numpy.sqrt(2 * (((wavelength * 2 * self.gamma() ** 2) / self.period_length) - 1)), 6)

        Kmax = self.calculate_K_from_gap(self.gap_min)
        Kmin = self.calculate_K_from_gap(self.gap_max)

        if numpy.isnan(K):
            if ConfirmDialog.confirmed(self, message="Impossible configuration. Set to Kmin=%f?" % (Kmin)):
                K = numpy.round(Kmin, 4)

        if (K > Kmax):
            if ConfirmDialog.confirmed(self, message="Needed K (%f) > Kmax (%f). Reset to Kmax?" % (K, Kmax)):
                K = numpy.round(Kmax, 4)

        if (K < Kmin):
            if ConfirmDialog.confirmed(self, message="Needed K (%f) < Kmin (%f). Reset to Kmin?" % (K, Kmin)):
                K = numpy.round(Kmin, 4)

        if which == VERTICAL:
            self.K_vertical = K
            self.K_horizontal = 0.0

        if which == BOTH:
            Kboth = round(K / numpy.sqrt(2), 6)
            self.K_vertical = Kboth
            self.K_horizontal = Kboth

        if which == HORIZONTAL:
            self.K_horizontal = K
            self.K_vertical = 0.0

        self.populate_settings_after_setting_K()
        self.update()

    def plot_graph(self, plot_canvas_index, curve_name, x_values, y_values, xtitle="", ytitle="",
                   color='blue', replace=True):
        self.plot_canvas[plot_canvas_index].addCurve(x_values, y_values, curve_name, symbol='', color=color,
                                                     replace=replace)  # '+', '^', ','
        self.plot_canvas[plot_canvas_index].setGraphXLabel(xtitle)
        self.plot_canvas[plot_canvas_index].setGraphYLabel(ytitle)
        self.plot_canvas[plot_canvas_index].replot()

    def compute_curves(self):
        """All the curves shown in the plot tabs, on a common gap axis.

        Returned so that the plots and the exported files are always the same
        numbers. Energies in eV, power in W, power density in W/mm2.
        """
        gap_mm = numpy.linspace(self.gap_min * 0.9, self.gap_max * 1.1, 1000)

        Karray = self.calculate_K_from_gap(gap_mm)
        Karray_horizontal = numpy.zeros_like(Karray)

        Bfield = Karray / (self.period_length * codata.e / (2 * numpy.pi * codata.m_e * codata.c))

        E1_array = self.calculate_resonance_energy(Karray)

        ptot = (self.number_of_periods / 6) * codata.value('characteristic impedance of vacuum') * \
               self.ring_current * codata.e * 2 * numpy.pi * codata.c * self.gamma() ** 2 * \
               (Karray ** 2 + Karray_horizontal ** 2) / self.period_length

        ### power density peak at a given distance, not yet implemented for helical undulators ###

        ### From: Undulators, Wigglers and their Applications - H. Onuki & P Elleaume ###
        ### Chapter 3: Undulator radiation eqs. 68 and 69 ###
        g_k = Karray * ((Karray ** 6) + (24 / 7) * (Karray ** 4) + 4 * (Karray ** 2) + (16 / 7)) / (
                    (1 + (Karray ** 2)) ** (7 / 2))

        p_dens_peak = ((21 * (self.gamma() ** 2)) / (16 * numpy.pi * Karray) * ptot * g_k) / (
                    (self.pow_dens_screen * 1e3) ** 2)

        return {"gap_mm"            : gap_mm,
                "K"                 : Karray,
                "B"                 : Bfield,
                "E1"                : E1_array,
                "harmonics"         : dict([(n, E1_array * n) for n in range(1, self.harmonic_max + 1)]),
                "power"             : ptot,
                "power_density_peak": p_dens_peak,
                }

    def update_plots(self):
        curves = self.compute_curves()
        gap_mm = curves["gap_mm"]

        self.plot_graph(0, self.titles()[0], gap_mm, curves["K"],
                        xtitle=self.xtitles()[0], ytitle=self.ytitles()[0])
        self.plot_graph(1, self.titles()[1], gap_mm, curves["B"],
                        xtitle=self.xtitles()[1], ytitle=self.ytitles()[1])
        #
        #
        #
        xtitle = "Photon energy [keV]"
        ytitle = "Gap [mm]"
        colors = ['green', 'black', 'red', 'brown', 'orange', 'pink'] * self.harmonic_max
        for i in range(1, self.harmonic_max + 1):
            self.plot_canvas[2].addCurve(curves["harmonics"][i] * 1e-3, gap_mm,
                                         "harmonic %d" % i,
                                         xlabel=xtitle, ylabel=ytitle,
                                         symbol='', color=colors[i - 1])

        self.plot_canvas[2].getLegendsDockWidget().setFixedHeight(150)
        self.plot_canvas[2].getLegendsDockWidget().setVisible(True)
        self.plot_canvas[2].setActiveCurve("harmonic 1")
        self.plot_canvas[2].replot()
        #
        #
        #
        self.plot_graph(3, self.titles()[3], gap_mm, curves["power"],
                        xtitle=self.xtitles()[3], ytitle=self.ytitles()[3])

        self.plot_graph(4, self.titles()[4], gap_mm, curves["power_density_peak"],
                        xtitle=self.xtitles()[4], ytitle=self.ytitles()[4])

    def update_script(self):

        script = """
import numpy
import scipy.constants as codata
from srxraylib.plot.gol import plot"""

        # inputs
        script += "\n\n#\n# inputs\n#"
        script += "\ngap_min                = %g # mm" % self.gap_min
        script += "\ngap_max                = %g # mm" % self.gap_max
        script += "\nperiod_length          = %g # m" % self.period_length
        script += "\nnumber_of_periods      = %g" % self.number_of_periods
        script += "\nring_current           = %g # A" % self.ring_current
        script += "\nelectron_energy_in_GeV = %g # GeV" % self.electron_energy_in_GeV
        script += "\npow_dens_screen        = %g # distance to screen in m" % self.pow_dens_screen
        script += "\nauto_harmonic_number   = %g" % self.auto_harmonic_number

        gap_method = self.current_gap_method()
        script += "\ngap_method             = %s" % repr(gap_method)
        script += "\ngap_parameters         = %s" % repr(self.get_gap_parameters())

        script += """

#
# calculations
#
gap_mm = numpy.linspace(gap_min * 0.9, gap_max * 1.1, 1000)

# get K vs gap, using the @@GAP_METHOD@@ parametrization
@@GAP_SCRIPT@@
# peak field of the device, from K and the period
Bfield = Karray / (period_length * codata.e / (2 * numpy.pi * codata.m_e * codata.c))

# resonance energy
gamma1 = 1e9 * electron_energy_in_GeV / (codata.m_e *  codata.c**2 / codata.e)
Karray_horizontal = numpy.zeros_like(Karray)

theta_x = 0.0
theta_z = 0.0
wavelength = (period_length / (2.0 * gamma1 ** 2)) * (1 + Karray ** 2 / 2.0 + Karray_horizontal ** 2 / 2.0 + gamma1 ** 2 * (theta_x ** 2 + theta_z ** 2))
energy_in_ev = codata.h * codata.c / wavelength / codata.e
E1_array = energy_in_ev

# power
ptot = (number_of_periods / 6) * codata.value('characteristic impedance of vacuum') * ring_current * codata.e * 2 * numpy.pi * codata.c * gamma1 ** 2 * (Karray ** 2 + Karray_horizontal ** 2) / period_length

### From: Undulators, Wigglers and their Applications - H. Onuki & P Elleaume ###
### Chapter 3: Undulator radiation eqs. 68 and 69 ###
g_k = Karray * ((Karray ** 6) + (24 / 7) * (Karray ** 4) + 4 * (Karray ** 2) + (16 / 7)) / ((1 + (Karray ** 2)) ** (7 / 2))

p_dens_peak = ((21 * (gamma1 ** 2)) / (16 * numpy.pi * Karray) * ptot * g_k) / ((pow_dens_screen * 1e3) ** 2)

#
# plots
#
plot(gap_mm, Karray, title="K vs Gap", xtitle="Gap [mm]", ytitle="K", show=0)
plot(gap_mm, Bfield, title="B vs Gap", xtitle="Gap [mm]", ytitle="B [T]", show=0)
plot(E1_array, gap_mm,
          E1_array * 3, gap_mm,
          E1_array * 5, gap_mm,
          title="Gap vs resonance energy", xtitle="Photon energy [eV]", ytitle="Gap [mm]",
          legend=['harmonic 1', 'harmonic 3', 'harmonic 5'], show=0)
plot(gap_mm, ptot,        title="Power vs Gap", xtitle="Gap [mm]", ytitle="Power [W]", show=0)
plot(gap_mm, p_dens_peak, title="Power density peak at screen vs Gap", xtitle="Gap [mm]", ytitle="Power density peak at screen [W/mm2]", show=1)
"""

        # the K(gap) part of the script depends on the gap parametrization method
        script = script.replace("@@GAP_METHOD@@", gap_method)
        script = script.replace("@@GAP_SCRIPT@@", GAP_METHODS[gap_method]["script"].strip())

        self.python_script.set_code(script)

    def calculate_resonance_energy(self, Karray):

        theta_x = 0.0
        theta_z = 0.0
        K_vertical = Karray
        K_horizontal = numpy.zeros_like(K_vertical)

        wavelength = (self.period_length / (2.0 * self.gamma() ** 2)) * \
                     (1 + K_vertical ** 2 / 2.0 + K_horizontal ** 2 / 2.0 + \
                      self.gamma() ** 2 * (theta_x ** 2 + theta_z ** 2))

        energy_in_ev = codata.h * codata.c / wavelength / codata.e

        return energy_in_ev

    def calculate_K_from_gap(self, gap_mm=None):
        if gap_mm is None: gap_mm = self.gap_mm

        return K_from_gap(gap_mm, self.current_gap_method(), self.get_gap_parameters())

    def calculate_gap_from_K(self, Kvalue=None):
        if Kvalue is None: Kvalue = self.K_vertical

        gap_mm_array = numpy.linspace(self.gap_min * 0.9, self.gap_max * 1.1, 1000)
        K_array = self.calculate_K_from_gap(gap_mm_array)

        if Kvalue < K_array.min():
            if ConfirmDialog.confirmed(self, message="K=%g is smaller than minimum=%g. Set to minimum?" % (
                    Kvalue, K_array.min())):
                Kvalue = K_array.min()
                self.K_vertical = Kvalue
                self.populate_settings_after_setting_K()
                self.update()

        if Kvalue > K_array.max():
            if ConfirmDialog.confirmed(self, message="K=%g is larger than maximum=%g. Set to maximum?" % (
                    Kvalue, K_array.max())):
                Kvalue = K_array.max()
                self.K_vertical = Kvalue
                self.populate_settings_after_setting_K()
                self.update()

        # use the analytical inverse if the method provides one, else interpolate
        gap = gap_from_K(Kvalue, self.current_gap_method(), self.get_gap_parameters())
        if not numpy.isfinite(gap):
            gap = numpy.interp(Kvalue, numpy.flip(K_array), numpy.flip(gap_mm_array))

        return gap

    def gamma(self):
        return 1e9 * self.electron_energy_in_GeV / (codata.m_e * codata.c ** 2 / codata.e)

    def set_visible(self):
        self.left_box_2_1.setVisible(self.type_of_properties == 0)
        self.left_box_2_2.setVisible(self.type_of_properties == 1)
        self.left_box_2_3.setVisible(self.type_of_properties == 2)

        self.update_gap_parametrization_box()

    def check_data(self):
        congruence.checkStrictlyPositiveNumber(self.electron_energy_in_GeV, "Energy")
        congruence.checkStrictlyPositiveNumber(self.electron_energy_spread, "Energy Spread")
        congruence.checkStrictlyPositiveNumber(self.ring_current, "Ring Current")
        congruence.checkStrictlyPositiveNumber(self.pow_dens_screen, "Distance to power density screen")

        if self.type_of_properties == 0:
            congruence.checkPositiveNumber(self.moment_xx, "Moment xx")
            congruence.checkPositiveNumber(self.moment_xpxp, "Moment xpxp")
            congruence.checkPositiveNumber(self.moment_yy, "Moment yy")
            congruence.checkPositiveNumber(self.moment_ypyp, "Moment ypyp")
        elif self.type_of_properties == 1:
            congruence.checkPositiveNumber(self.electron_beam_size_h, "Horizontal Beam Size")
            congruence.checkPositiveNumber(self.electron_beam_divergence_h, "Vertical Beam Size")
            congruence.checkPositiveNumber(self.electron_beam_size_v, "Horizontal Beam Divergence")
            congruence.checkPositiveNumber(self.electron_beam_divergence_v, "Vertical Beam Divergence")
        elif self.type_of_properties == 2:
            congruence.checkPositiveNumber(self.electron_beam_emittance_h, "Horizontal Beam Emittance")
            congruence.checkPositiveNumber(self.electron_beam_emittance_v, "Vertical Beam Emittance")
            congruence.checkNumber(self.electron_beam_alpha_h, "Horizontal Beam Alpha")
            congruence.checkNumber(self.electron_beam_alpha_v, "Vertical Beam Alpha")
            congruence.checkNumber(self.electron_beam_beta_h, "Horizontal Beam Beta")
            congruence.checkNumber(self.electron_beam_beta_v, "Vertical Beam Beta")
            congruence.checkNumber(self.electron_beam_eta_h, "Horizontal Beam Dispersion Eta")
            congruence.checkNumber(self.electron_beam_eta_v, "Vertical Beam Dispersion Eta")
            congruence.checkNumber(self.electron_beam_etap_h, "Horizontal Beam Dispersion Eta'")
            congruence.checkNumber(self.electron_beam_etap_v, "Vertical Beam Dispersion Eta'")

        self.check_magnetic_structure()

    def send_data(self):
        try:
            self.check_data()
            self.Outputs.SynedData.send(Beamline(light_source=self.get_light_source(check_for_wiggler=True)))
            # self.send("SynedData", Beamline(light_source=self.get_light_source(check_for_wiggler=True)))
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e.args[0]) if len(e.args) else str(e), QMessageBox.Ok)
            self.setStatusMessage("")
            self.progressBarFinished()

    def get_electron_beam(self):
        electron_beam = ElectronBeam(energy_in_GeV=self.electron_energy_in_GeV,
                                     energy_spread=self.electron_energy_spread,
                                     current=self.ring_current,
                                     number_of_bunches=self.number_of_bunches)

        if self.type_of_properties == 0:
            electron_beam.set_moments_horizontal(self.moment_xx, self.moment_xxp, self.moment_xpxp)
            electron_beam.set_moments_vertical(self.moment_yy, self.moment_yyp, self.moment_ypyp)

        elif self.type_of_properties == 1:
            electron_beam.set_sigmas_all(sigma_x=self.electron_beam_size_h,
                                         sigma_y=self.electron_beam_size_v,
                                         sigma_xp=self.electron_beam_divergence_h,
                                         sigma_yp=self.electron_beam_divergence_v)

        elif self.type_of_properties == 2:
            if self.electron_beam_emittance_h == 0:  # TODO, remove when fixing syned electron_beam
                electron_beam.set_moments_horizontal(0, 0, 0)
            else:
                electron_beam.set_twiss_horizontal(self.electron_beam_emittance_h,
                                                   self.electron_beam_alpha_h,
                                                   self.electron_beam_beta_h)
            electron_beam.set_dispersion_horizontal(self.electron_beam_eta_h,
                                                    self.electron_beam_etap_h)

            if self.electron_beam_emittance_v == 0:  # TODO, remove when fixing syned electron_beam
                electron_beam.set_moments_vertical(0, 0, 0)
            else:
                electron_beam.set_twiss_vertical(self.electron_beam_emittance_v,
                                                 self.electron_beam_alpha_v,
                                                 self.electron_beam_beta_v)
            electron_beam.set_dispersion_vertical(self.electron_beam_eta_v,
                                                  self.electron_beam_etap_v)

        elif self.type_of_properties == 3:
            electron_beam.set_moments_all(0, 0, 0, 0, 0, 0)
        else:
            raise NotImplementedError()

        return electron_beam

    def get_light_source(self, check_for_wiggler=False):
        return LightSource(name=self.current_id_label(),
                           electron_beam=self.get_electron_beam(),
                           magnetic_structure=self.get_magnetic_structure(check_for_wiggler=check_for_wiggler))

    def callResetSettings(self):
        if ConfirmDialog.confirmed(parent=self, message="Confirm Reset of the Fields?"):
            try:
                self.resetSettings()
            except:
                pass

    #
    # databases: fetched from the web, with the copy in the package as fallback
    #
    def current_data_source(self):
        if 0 <= self.data_source_index < len(DATA_SOURCES): return DATA_SOURCES[self.data_source_index]
        return DATA_SOURCE_AUTO

    def load_id_database(self):
        self.data_dict, self.data_url, self.data_source_used, self.data_failures = \
            load_database(ID_DATABASE_FILENAME, self.current_data_source(), parse_id_database_yaml)

    def load_storage_ring_database(self):
        self.storage_ring_dict, self.storage_ring_url, self.storage_ring_source_used, self.storage_ring_failures = \
            load_database(STORAGE_RING_DATABASE_FILENAME, self.current_data_source(), parse_storage_rings_yaml)

    def set_data_source(self):
        """Reload both databases and rebuild the two selection combo boxes."""
        self.load_id_database()
        self.load_storage_ring_database()

        self.refresh_database_combos()
        self.update_data_source_status()

        # a source chosen by hand must report its failure instead of silently
        # falling back; Auto already prints what it skipped
        failures = self.unique_data_failures()
        if failures and self.current_data_source() != DATA_SOURCE_AUTO:
            QMessageBox.warning(self, "Parameter files not available",
                                "Could not read the parameter files from %s:\n\n%s"
                                % (self.current_data_source(), "\n".join(failures)),
                                QMessageBox.StandardButton.Ok)

        self.update()

    def refresh_database_combos(self):
        """Repopulate the device and storage ring combo boxes, keeping the selections."""
        for combo, items, index in ((self.id_combo, self.get_id_list(),
                                     self.get_id_index(self.ebs_id_name)),
                                    (self.storage_ring_combo, self.get_storage_ring_list(),
                                     self.get_storage_ring_index(self.storage_ring_name))):
            combo.blockSignals(True)
            combo.clear()
            for item in items: combo.addItem(item)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)

        self.ebs_id_index = self.get_id_index(self.ebs_id_name)
        self.storage_ring_index = self.get_storage_ring_index(self.storage_ring_name)

        if self.current_id() is not None:
            self.populate_gap_parametrization()
            self.populate_magnetic_structure()

    def unique_data_failures(self):
        """Both files usually fail on the same sources: report each reason once."""
        failures = []
        for failure in (self.data_failures or []) + (self.storage_ring_failures or []):
            if failure not in failures: failures.append(failure)

        return failures

    def sources_not_reached(self):
        """Names of the sources that were tried and did not work."""
        used = [self.data_source_used, self.storage_ring_source_used]
        tried = DATA_SOURCE_PRIORITY if self.current_data_source() == DATA_SOURCE_AUTO \
            else [self.current_data_source()]

        return [source for source in tried
                if source not in used and any(data_file_location(source, "") in f
                                              for f in self.unique_data_failures())]

    def update_data_source_status(self):
        # the databases are loaded before the GUI exists, so this can be called early
        if not hasattr(self, "data_source_label"): return

        text = "%d insertion devices  -  %d storage rings" % (len(self.data_dict), len(self.storage_ring_dict))
        text += "\nSource: %s" % (self.data_source_used or "none, no parameters loaded")

        not_reached = self.sources_not_reached()
        if not_reached: text += "\nNot available: %s" % ", ".join(not_reached)

        self.data_source_label.setText(text)

add_widget_parameters_to_module(__name__)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    ow = OWEBS()
    ow.show()
    app.exec()
    ow.saveSettings()