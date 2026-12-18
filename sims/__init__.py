"""
sims
====

Lightweight simulation, control and estimation utilities.

Public API
----------
- RigidBodySim: Rigid-body simulation and visualization.
- MomentumPID: Intrinsic momentum-based PID control.
- LinearKF: Linear Kalman filtering.
- LinearGaussianSystemSyms: Symbolic linear Gaussian systems.
- SO3IMUSensorFusionEKF: Intrinsic IMU sensor fusion.
- SO3IMUSensorFusionBiasEKF: Intrinsic IMU sensor fusion
  with bias estimation.
"""

from __future__ import annotations


# --- Version ---

try:
    from importlib.metadata import (
        version as _pkg_version,
        PackageNotFoundError
    )

except Exception:  # pragma: no cover
    _pkg_version = None
    PackageNotFoundError = Exception


def _get_version() -> str:

    if _pkg_version is None:
        return "0.0.0"

    try:
        return _pkg_version("rigid-body-sim")

    except PackageNotFoundError:
        return "0.0.0"


__version__ = _get_version()


# --- Simulation and control ---

from .rigid_body_sim import RigidBodySim
from .momentum_pid import MomentumPID


# --- Estimation ---

from .kalman_filter import (
    LinearKF,
    LinearGaussianSystemSyms,
    SO3IMUSensorFusionEKF,
    SO3IMUSensorFusionBiasEKF
)


# --- Public API ---

__all__ = [
    "RigidBodySim",
    "MomentumPID",
    "LinearKF",
    "LinearGaussianSystemSyms",
    "SO3IMUSensorFusionEKF",
    "SO3IMUSensorFusionBiasEKF",
    "__version__",
    "about"
]


def about() -> str:
    """Return a short, human-readable package description."""

    return (
        f"sims v{__version__} — "
        "geometric mechanics, simulation, "
        "intrinsic control and estimation utilities."
    )
