"""Aerial Manipulation Simulation and Research Framework.

A modular, high-fidelity research stack providing coupled floating-base dynamics,
trajectory generation, geometric control, and plug-and-play residual dynamics learning.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Aerial Manipulation Research Team"

# Resilient subpackage imports allowing pure JAX or pure PyTorch environments
try:
    from . import control
except ImportError:
    control = None

try:
    from . import data
except ImportError:
    data = None

try:
    from . import dynamics
except ImportError:
    dynamics = None

try:
    from . import learning
except ImportError:
    learning = None

try:
    from . import utils
except ImportError:
    utils = None

__all__ = [
    "__version__",
    "__author__",
    "control",
    "data",
    "dynamics",
    "learning",
    "utils",
]
