#! /usr/bin/env python3

# coding: utf-8
# /*##########################################################################
#
# Copyright (c) 2025 European Synchrotron Radiation Facility
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# ###########################################################################*/

#
# Memorandum: 
#
#
# Install from pypi:
#     pip install OASYS2-PETRA-EXTENSIONS
#
# Install from sources (devel):
#     git clone https://github.com/martinseyrich/OASYS2-PETRA-EXTENSIONS
#     cd OASYS2-PETRA-EXTENSIONS
#     python -m pip install -e . --no-deps --no-binary :all:
#
# Upload to pypi (when uploading, increment the version number):
#     python setup.py register (only once, not longer needed)
#     # use python > 3.10, pip > 25.2 (packages needed: twine)
#     rm -fR dist
#     python setup.py sdist
#     python -m twine upload dist/*
#

__authors__ = ["Martin Seyrich", "M Sanchez del Rio"]
__license__ = "MIT"
__date__ = "01/07/2026"

import os
import sys
from setuptools import find_packages, setup

NAME = 'OASYS2-PETRA-EXTENSIONS'
VERSION = '0.0.1'
ISRELEASED = False

DESCRIPTION = 'oasys2-petra-extensions'
README_FILE = os.path.join(os.path.dirname(__file__), 'README.md')
LONG_DESCRIPTION = open(README_FILE).read()
AUTHOR = 'Martin Seyrich'
AUTHOR_EMAIL = 'martin.seyrich@desy.de'
URL = 'https://github.com/martinseyrich/OASYS2-PETRA-EXTENSIONS'
DOWNLOAD_URL = 'https://github.com/martinseyrich/OASYS2-PETRA-EXTENSIONS'
LICENSE = __license__

KEYWORDS = [
    'ray tracing',
    'wave optics',
    'x-ray optics',
    'oasys2',
    ]

CLASSIFIERS = [
    'Development Status :: 4 - Beta',
    'Environment :: X11 Applications :: Qt',
    'Environment :: Console',
    'Environment :: Plugins',
    'Programming Language :: Python :: 3',
    'Intended Audience :: Science/Research',
    ]

SETUP_REQUIRES = (
                  'setuptools',
                  )

INSTALL_REQUIRES = (
                    'oasys2>=0.0.51',
                    'pandas',
                    'numba',
                    "joblib",
                    "pyyaml",
                    )

PACKAGES = find_packages(exclude=('*.tests', '*.tests.*', 'tests.*', 'tests'))

PACKAGE_DATA = {
    # "orangecontrib.petra.oasys.widgets.extension":["icons/*.png", "icons/*.jpg"],
    "orangecontrib.petra.syned.widgets.extension": ["icons/*.png", "icons/*.jpg"],
    # "orangecontrib.petra.xoppy.widgets.extension": ["icons/*.png", "icons/*.jpg"],
    # "orangecontrib.petra.shadow4.widgets.extension": ["icons/*.png", "icons/*.jpg", "miscellanea/*.txt"],
    # "orangecontrib.petra.wofry.widgets.extension":["icons/*.png", "icons/*.jpg"],
    # "orangecontrib.petra.srw.widgets.extension":["icons/*.png", "icons/*.jpg"],
    }

ENTRY_POINTS = {
    'oasys2.addons' : (
                        "PETRA = orangecontrib.petra",
                       ),
    'oasys2.widgets' : (
                        # "PETRA Oasys   = orangecontrib.petra.oasys.widgets.extension",
                        "PETRA Syned   = orangecontrib.petra.syned.widgets.extension",
                        # "PETRA XOPPY   = orangecontrib.petra.xoppy.widgets.extension",
                        # "PETRA Shadow4 = orangecontrib.petra.shadow4.widgets.extension",
                        # "PETRA Wofry   = orangecontrib.petra.wofry.widgets.extension",
                        # "PETRA SRW     = orangecontrib.petra.srw.widgets.extension",
                        ),
    }

if __name__ == '__main__':
    setup(
          name = NAME,
          version = VERSION,
          description = DESCRIPTION,
          long_description = LONG_DESCRIPTION,
          long_description_content_type='text/markdown',
          author = AUTHOR,
          author_email = AUTHOR_EMAIL,
          url = URL,
          download_url = DOWNLOAD_URL,
          license = LICENSE,
          keywords = KEYWORDS,
          classifiers = CLASSIFIERS,
          packages = PACKAGES,
          package_data = PACKAGE_DATA,
          setup_requires = SETUP_REQUIRES,
          install_requires = INSTALL_REQUIRES,
          entry_points = ENTRY_POINTS,
          include_package_data = True,
          zip_safe = False,
          )
