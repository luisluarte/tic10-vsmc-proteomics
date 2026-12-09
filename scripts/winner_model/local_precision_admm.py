"""
Stage 3: Local Manifold Geometry via Laplacian-Regularized Precision Estimation
(Section 5, Eqs. 10-12).

Implements exact primal-dual ADMM Graphical Lasso with spectral SPD guarantees
across three selectable Laplacian regularization priors:
  1. 'verbatim_eq11'       : S_tilde = S_m + gamma1 * L_bal,m         (Eq. 11 as printed)
  2. 'harmonic_prior'      : S_tilde = S_m + gamma1 * L_bal,m^{-1}    (physically consistent Wishart prior)
  3. 'frobenius_precision' : -0.5 * gamma1 * ||Theta - tau * L_bal||_F^2 (direct precision shrinkage)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.linalg


@dataclass
class LocalPrecisionChartResult:
    theta: np.ndarray          # Estimated SPD precision matrix Theta_hat_m in S_{++}^{d_m}
    min_eig: float             # Minimum eigenvalue (> 0)
    max_eig: float             # Maximum eigenvalue
    cond_num: float            # Spectral condition number kappa(Theta_hat_m)
    sparsity_off_diag: float   # Fraction of near-zero off-diagonal entries
    admm_iters: int            # ADMM iterations until convergence
    converged: bool            # Primal & dual residual convergence flag


def solve_local_precision_admm(
    S_m: np.ndarray,
    L_bal: np.ndarray,
    gamma1: float = 0.15,
    gamma2: float = 0.02,
    mode: str = "harmonic_prior",
    tau: float = 1.0,
    rho: float = 1.0,
    tol: float = 1e-7,
    max_iter: int = 600,
) -> LocalPrecisionChartResult:
    """
    Solve penalized Gaussian log-determinant precision estimation in S_{++}^{d_m}.

    Even when sample count N = 5 << d_m (so S_m has rank <= 4), the spectral proximal
    step guarantees strictly positive eigenvalues at every iteration.
    """
    S_sym = 0.5 * (S_m + S_m.T)
    L_sym = 0.5 * (L_bal + L_bal.T)
    d = S_sym.shape[0]

    if d == 1:
        # 1D balance (2-node subgraph): exact closed-form quadratic solution
        l_val = max(float(L_sym[0, 0]), 1e-12)
        s_val = max(float(S_sym[0, 0]), 0.0)
        if mode == "verbatim_eq11":
            denom = max(s_val + gamma1 * l_val, 1e-8)
            th = np.array([[1.0 / denom]], dtype=np.float64)
        elif mode == "harmonic_prior":
            denom = max(s_val + gamma1 / l_val, 1e-8)
            th = np.array([[1.0 / denom]], dtype=np.float64)
        elif mode == "frobenius_precision":
            # d/dtheta [ln theta - s*theta - 0.5*gamma1*(theta - tau*l)^2] = 0
            # => gamma1*theta^2 + (s - gamma1*tau*l)*theta - 1 = 0
            if gamma1 <= 0:
                th_val = 1.0 / max(s_val, 1e-8)
            else:
                b = s_val - gamma1 * tau * l_val
                th_val = (-b + np.sqrt(b * b + 4.0 * gamma1)) / (2.0 * gamma1)
            th = np.array([[th_val]], dtype=np.float64)
        else:
            raise ValueError(f"Unknown precision regularization mode: {mode}")
        val = float(th[0, 0])
        return LocalPrecisionChartResult(
            theta=th,
            min_eig=val,
            max_eig=val,
            cond_num=1.0,
            sparsity_off_diag=1.0,
            admm_iters=1,
            converged=True,
        )

    if mode == "verbatim_eq11":
        S_tilde = S_sym + gamma1 * L_sym
        eff_rho = rho
        frob_shift = None
    elif mode == "harmonic_prior":
        # L_bal is strictly SPD for connected G_m; add tiny floor for numerical safety
        evals_l, evecs_l = scipy.linalg.eigh(L_sym)
        inv_evals_l = 1.0 / np.maximum(evals_l, 1e-10)
        L_bal_inv = (evecs_l * inv_evals_l) @ evecs_l.T
        S_tilde = S_sym + gamma1 * L_bal_inv
        eff_rho = rho
        frob_shift = None
    elif mode == "frobenius_precision":
        S_tilde = S_sym
        eff_rho = rho + gamma1
        frob_shift = gamma1 * tau * L_sym
    else:
        raise ValueError(f"Unknown precision regularization mode: {mode}")

    # Fast closed-form shortcut when gamma2 == 0 and mode in {verbatim_eq11, harmonic_prior}
    if gamma2 == 0.0 and frob_shift is None:
        evals_s, evecs_s = scipy.linalg.eigh(S_tilde)
        if np.all(evals_s > 1e-11):
            theta_eigs = 1.0 / evals_s
            Theta = (evecs_s * theta_eigs) @ evecs_s.T
            Theta = 0.5 * (Theta + Theta.T)
            min_e = float(theta_eigs.min())
            max_e = float(theta_eigs.max())
            return LocalPrecisionChartResult(
                theta=Theta,
                min_eig=min_e,
                max_eig=max_e,
                cond_num=max_e / max(min_e, 1e-15),
                sparsity_off_diag=0.0,
                admm_iters=1,
                converged=True,
            )

    Z = np.eye(d, dtype=np.float64)
    U = np.zeros((d, d), dtype=np.float64)
    off_mask = ~np.eye(d, dtype=bool)
    Theta = Z.copy()
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        rhs = rho * (Z - U) - S_tilde
        if frob_shift is not None:
            rhs = rhs + frob_shift
        rhs = 0.5 * (rhs + rhs.T)

        evals, evecs = scipy.linalg.eigh(rhs)
        theta_eigs = (evals + np.sqrt(evals * evals + 4.0 * eff_rho)) / (2.0 * eff_rho)
        Theta = (evecs * theta_eigs) @ evecs.T

        Z_prev = Z
        Z = Theta + U
        if gamma2 > 0.0:
            thresh = gamma2 / rho
            Z_off = Z[off_mask]
            Z[off_mask] = np.sign(Z_off) * np.maximum(np.abs(Z_off) - thresh, 0.0)

        U = U + Theta - Z

        r_norm = float(np.linalg.norm(Theta - Z, ord="fro"))
        s_norm = float(rho * np.linalg.norm(Z - Z_prev, ord="fro"))
        if r_norm < tol and s_norm < tol:
            converged = True
            break

    # Use spectral Theta (strictly SPD) symmetrized; if gamma2 > 0 and Z is SPD, project cleanly
    Theta = 0.5 * (Theta + Theta.T)
    if gamma2 > 0.0:
        Z_sym = 0.5 * (Z + Z.T)
        z_evals = scipy.linalg.eigvalsh(Z_sym)
        if z_evals[0] > 1e-9:
            Theta = Z_sym
            final_evals = z_evals
        else:
            final_evals = scipy.linalg.eigvalsh(Theta)
    else:
        final_evals = scipy.linalg.eigvalsh(Theta)

    min_e = float(final_evals[0])
    max_e = float(final_evals[-1])
    off_vals = Theta[off_mask]
    sparsity = float(np.mean(np.abs(off_vals) < 1e-6)) if len(off_vals) > 0 else 1.0

    return LocalPrecisionChartResult(
        theta=Theta,
        min_eig=min_e,
        max_eig=max_e,
        cond_num=max_e / max(min_e, 1e-15),
        sparsity_off_diag=sparsity,
        admm_iters=it,
        converged=converged,
    )


def elastic_deformation_energy(delta_z: np.ndarray, theta: np.ndarray) -> float:
    """Quadratic elastic compliance energy E_m(dz) = 0.5 * dz^T Theta_hat_m dz (Eq. 12)."""
    dz = np.asarray(delta_z, dtype=np.float64).ravel()
    return float(0.5 * (dz @ theta @ dz))


def jeffreys_precision_divergence(theta_ctrl: np.ndarray, theta_trt: np.ndarray) -> float:
    """
    Symmetric Jeffreys KL divergence D_KL(N(0, Theta_ctrl^-1) || N(0, Theta_trt^-1))
    + D_KL(N(0, Theta_trt^-1) || N(0, Theta_ctrl^-1)) = 0.5 * tr(Theta_c Theta_t^-1 + Theta_t Theta_c^-1 - 2I).
    """
    d = theta_ctrl.shape[0]
    sol_ct = scipy.linalg.solve(theta_trt, theta_ctrl, assume_a="pos")
    sol_tc = scipy.linalg.solve(theta_ctrl, theta_trt, assume_a="pos")
    val = 0.5 * (np.trace(sol_ct) + np.trace(sol_tc) - 2.0 * d)
    return float(max(0.0, val))
