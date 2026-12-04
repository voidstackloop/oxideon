"""Physics-Informed Neural Networks (PINNs) and PDE Residual Solvers for Oxideon.

Enables solving scientific forward and inverse differential equations via autograd:
  - PINNLoss: Joint loss balancing boundary/measurement data and physical PDE residuals
  - heat_equation_residual: Thermal diffusion equation residual (u_t - alpha * u_xx)
  - wave_equation_residual: Hyperbolic acoustic/wave equation residual (u_tt - c^2 * u_xx)
  - burgers_equation_residual: Non-linear viscous Burgers' fluid equation residual (u_t + u * u_x - nu * u_xx)
  - navier_stokes_2d_residual: Incompressible 2D Navier-Stokes momentum residuals
  - navier_stokes_2d_continuity: Incompressibility (mass conservation) residual u_x + v_y
"""

from typing import Tuple, Optional, Any, Callable
import numpy as np

from .oxideon import Tensor as _Tensor, from_numpy as _from_numpy
from .tensor_utils import _coerce_same_dtype as _coerce
from .nn import Module


class PINNLoss(Module):
    """Composite loss balancing supervised boundary/initial conditions with PDE conservation laws."""

    def __init__(self, pde_weight: float = 1.0, data_weight: float = 1.0):
        super().__init__()
        if pde_weight < 0.0:
            raise ValueError(f"pde_weight must be >= 0, got {pde_weight}")
        if data_weight < 0.0:
            raise ValueError(f"data_weight must be >= 0, got {data_weight}")
        self.pde_weight = float(pde_weight)
        self.data_weight = float(data_weight)

    def forward(
        self,
        pred_data: Any,
        true_data: Any,
        pde_residual: Any,
    ) -> _Tensor:
        """Computes: L = data_weight * MSE(pred, true) + pde_weight * mean(pde_residual^2)."""
        pred_data, true_data, pde_residual = _coerce(pred_data, true_data, pde_residual)

        if pred_data.shape != true_data.shape:
            raise ValueError(f"Data shape mismatch: pred_data {pred_data.shape} != true_data {true_data.shape}")
        diff_data = pred_data - true_data
        l_data = (diff_data * diff_data).mean()

        l_pde = (pde_residual * pde_residual).mean()

        return l_data * self.data_weight + l_pde * self.pde_weight


def heat_equation_residual(
    u_t: Any, u_xx: Any, alpha: float = 0.01
) -> _Tensor:
    """Computes Heat equation residual: R = u_t - alpha * u_xx."""
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    t_ut, t_uxx = _coerce(u_t, u_xx)
    if t_ut.shape != t_uxx.shape:
        raise ValueError(f"Shape mismatch: u_t shape {t_ut.shape} != u_xx shape {t_uxx.shape}")
    return t_ut - (t_uxx * float(alpha))


def wave_equation_residual(
    u_tt: Any, u_xx: Any, c: float = 1.0
) -> _Tensor:
    """Computes Wave equation residual: R = u_tt - c^2 * u_xx."""
    if c <= 0.0:
        raise ValueError(f"c must be > 0, got {c}")
    t_utt, t_uxx = _coerce(u_tt, u_xx)
    if t_utt.shape != t_uxx.shape:
        raise ValueError(f"Shape mismatch: u_tt shape {t_utt.shape} != u_xx shape {t_uxx.shape}")
    return t_utt - (t_uxx * float(c ** 2))


def burgers_equation_residual(
    u: Any, u_t: Any, u_x: Any, u_xx: Any, nu: float = 0.01
) -> _Tensor:
    """Computes Burgers' equation residual: R = u_t + u * u_x - nu * u_xx."""
    if nu < 0.0:
        raise ValueError(f"nu must be >= 0, got {nu}")
    t_u, t_ut, t_ux, t_uxx = _coerce(u, u_t, u_x, u_xx)
    if not (list(t_u.shape) == list(t_ut.shape) == list(t_ux.shape) == list(t_uxx.shape)):
        raise ValueError(
            f"Shape mismatch across Burgers' inputs: u={t_u.shape}, u_t={t_ut.shape}, u_x={t_ux.shape}, u_xx={t_uxx.shape}"
        )
    return t_ut + (t_u * t_ux) - (t_uxx * float(nu))


def navier_stokes_2d_residual(
    u: Any,
    v: Any,
    u_t: Any,
    v_t: Any,
    u_x: Any,
    u_y: Any,
    v_x: Any,
    v_y: Any,
    u_xx: Any,
    u_yy: Any,
    v_xx: Any,
    v_yy: Any,
    p_x: Any,
    p_y: Any,
    rho: float = 1.0,
    nu: float = 0.01,
) -> Tuple[_Tensor, _Tensor]:
    """Computes 2D incompressible Navier-Stokes momentum residuals (res_u, res_v)."""
    if rho <= 0.0:
        raise ValueError(f"rho must be > 0, got {rho}")
    if nu < 0.0:
        raise ValueError(f"nu must be >= 0, got {nu}")

    (t_u, t_v, t_ut, t_vt, t_ux, t_uy, t_vx, t_vy, t_uxx, t_uyy, t_vxx, t_vyy, t_px, t_py) = _coerce(
        u, v, u_t, v_t, u_x, u_y, v_x, v_y, u_xx, u_yy, v_xx, v_yy, p_x, p_y)
    terms = {"u": t_u, "v": t_v, "u_t": t_ut, "v_t": t_vt, "u_x": t_ux, "u_y": t_uy, "v_x": t_vx, "v_y": t_vy,
             "u_xx": t_uxx, "u_yy": t_uyy, "v_xx": t_vxx, "v_yy": t_vyy, "p_x": t_px, "p_y": t_py}
    shapes = {name: list(t.shape) for name, t in terms.items()}
    if len({tuple(sh) for sh in shapes.values()}) != 1:
        # a [N] term broadcast against [N, 1] terms gave an [N, N] residual and a meaningless loss
        raise ValueError(f"Shape mismatch across Navier-Stokes inputs: {shapes}")

    inv_rho = 1.0 / float(rho)
    nu_f = float(nu)

    res_u = t_ut + (t_u * t_ux) + (t_v * t_uy) + (t_px * inv_rho) - ((t_uxx + t_uyy) * nu_f)
    res_v = t_vt + (t_u * t_vx) + (t_v * t_vy) + (t_py * inv_rho) - ((t_vxx + t_vyy) * nu_f)

    return res_u, res_v


def navier_stokes_2d_continuity(u_x: Any, v_y: Any) -> _Tensor:
    """Incompressibility residual R = u_x + v_y (zero divergence); add mean(R^2) to the PINN loss next to the
    momentum residuals, which alone do not enforce mass conservation."""
    t_ux, t_vy = _coerce(u_x, v_y)
    if list(t_ux.shape) != list(t_vy.shape):
        raise ValueError(f"Shape mismatch: u_x {t_ux.shape} != v_y {t_vy.shape}")
    return t_ux + t_vy


__all__ = [
    "navier_stokes_2d_continuity",
    "PINNLoss",
    "heat_equation_residual",
    "wave_equation_residual",
    "burgers_equation_residual",
    "navier_stokes_2d_residual",
]
