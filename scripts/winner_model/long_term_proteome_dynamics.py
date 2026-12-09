"""Phase 8 Core Module: Manifold-Native Forward Dynamical Model of Long-Term
Proteome Balance on the Aitchison Simplex S^D.

Evolves the acute VSMC TIC10 proteome snapshot `y_obs` (`z_0 = Psi @ y_obs`)
purely via `winner_model`'s precision geometry `Omega_AB1(rho*=0.30) + lambda_EBI * (I - Pi_EBI)`,
Liebig orphan-subunit stoichiometric clearance, `STATE-OT` nuclear ISR transcriptional
maturation, and nonlinear `TIM23`-import / `GFM2`-mitoribosome replenishment gating across:
  1. Regime 1 — Sustained Chronic TIC10 Exposure (`t -> inf`, Drug ON):
       Forecasts the chronic treated steady-state balance `y_inf^(chronic)` in `H_CLR`
       and the continuous relaxation trajectory `y^(chronic)(t)`.
  2. Regime 2 — Post-Washout Homeostatic Recovery (`t -> inf`, Drug OFF):
       Forecasts the homeostatic recovery trajectory `y^(washout)(t) -> 0` under both
       nonlinear biogenesis-gated flow and un-gated linear Markov relaxation, quantifying
       per-protein and per-complex Recovery Half-Times `t_50` and Hysteresis Lag Ratios
       `H_lag = t_50^(gated) / t_50^(linear)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.integrate
import scipy.linalg


@dataclass
class ChronicEquilibriumResult:
    """Container for Sustained Chronic TIC10 dynamical trajectory and fixed point."""

    t_grid: np.ndarray                 # (T,) pseudotime grid [0 .. T_max]
    y_traj_clr: np.ndarray             # (T, D) CLR trajectory y(t), y(0) = y_obs_clr
    y_chronic_inf: np.ndarray          # (D,) exact self-consistent fixed point y_inf^(chronic)
    y_schur_exact_inf: np.ndarray      # (D,) analytical lambda_EBI -> inf Schur projection limit
    c_tim23_traj: np.ndarray           # (T,) functional TIM23 import capacity in [c_floor, 1]
    c_mitoribo_traj: np.ndarray        # (T,) functional mitoribosome+GFM2 capacity in [c_floor, 1]
    lyapunov_energy_traj: np.ndarray   # (T,) chronic free energy F(z(t)) evaluated along trajectory
    stoich_fracture_traj: np.ndarray   # (T,) obligate complex fracture energy y(t)^T K_EBI y(t)
    max_simplex_closure_err: float     # max_t |1^T y(t)|
    ode_vs_fixed_point_max_diff: float # ||y(T_max) - y_chronic_inf||_inf
    fixed_point_iters: int


@dataclass
class WashoutRecoveryResult:
    """Container for Post-Washout Homeostatic Recovery & Hysteresis analysis."""

    t_grid: np.ndarray                   # (T,) pseudotime grid [0 .. T_max]
    y_gated_traj_clr: np.ndarray         # (T, D) nonlinear TIM23/mitoribo-gated recovery
    y_linear_traj_clr: np.ndarray        # (T, D) un-gated linear Markov recovery (kappa = 0)
    c_tim23_traj: np.ndarray             # (T,) TIM23 gate reopening curve
    c_mitoribo_traj: np.ndarray          # (T,) Mitoribosome+GFM2 gate reopening curve
    lyapunov_homeo_traj: np.ndarray      # (T,) V(z(t)) = 0.5 * z^T Omega_homeo z -> 0
    t50_gated: np.ndarray                # (D,) gated half-recovery pseudotime
    t50_linear: np.ndarray               # (D,) linear half-recovery pseudotime
    hysteresis_lag_ratio: np.ndarray     # (D,) H_lag = t50_gated / t50_linear
    max_simplex_closure_err: float


def smooth_liebig_softmin(values: np.ndarray, beta: float = 4.0) -> float:
    """Smooth Liebig limiting-subunit soft-minimum `-1/beta * ln(mean(exp(-beta * u)))`."""
    u = np.asarray(values, dtype=np.float64).ravel()
    if u.size == 0:
        return 0.0
    if beta <= 0.0:
        return float(np.mean(u))
    # Log-sum-exp shift for numerical stability
    scaled = -float(beta) * u
    m_max = float(np.max(scaled))
    lse = m_max + float(np.log(np.mean(np.exp(scaled - m_max))))
    return float(-lse / float(beta))


def compute_biogenesis_gate_capacities(
    y_clr: np.ndarray,
    tim23_indices: np.ndarray,
    mitoribo_indices: np.ndarray,
    kappa_imp: float = float(np.log(2.0)),
    kappa_mt: float = float(np.log(2.0)),
    beta_liebig: float = 4.0,
    c_floor: float = 0.08,
) -> tuple[float, float]:
    """Compute dimensionless `TIM23` import capacity and `GFM2`/mitoribosome translation
    capacity in `[c_floor, 1.0]` from instantaneous CLR log2 abundances `y_clr`.
    """
    y = np.asarray(y_clr, dtype=np.float64).ravel()
    if len(tim23_indices) > 0 and kappa_imp > 0.0:
        lim_tim23 = min(0.0, smooth_liebig_softmin(y[tim23_indices], beta=beta_liebig))
        c_tim = float(np.clip(np.exp(float(kappa_imp) * lim_tim23), c_floor, 1.0))
    else:
        c_tim = 1.0

    if len(mitoribo_indices) > 0 and kappa_mt > 0.0:
        lim_mt = min(0.0, float(np.mean(y[mitoribo_indices])))
        c_mt = float(np.clip(np.exp(float(kappa_mt) * lim_mt), c_floor, 1.0))
    else:
        c_mt = 1.0

    return c_tim, c_mt


def build_node_mobility_vector(
    y_clr: np.ndarray,
    nuc_mito_interior_mask: np.ndarray,
    mtdna_encoded_mask: np.ndarray,
    tim23_indices: np.ndarray,
    mitoribo_indices: np.ndarray,
    kappa_imp: float = float(np.log(2.0)),
    kappa_mt: float = float(np.log(2.0)),
    beta_liebig: float = 4.0,
    c_floor: float = 0.08,
) -> tuple[np.ndarray, float, float]:
    """Build node-space turnover/replenishment mobility vector `m(y) in [c_floor, 1]^D`."""
    d_total = len(y_clr)
    c_tim, c_mt = compute_biogenesis_gate_capacities(
        y_clr,
        tim23_indices,
        mitoribo_indices,
        kappa_imp=kappa_imp,
        kappa_mt=kappa_mt,
        beta_liebig=beta_liebig,
        c_floor=c_floor,
    )
    m = np.ones(d_total, dtype=np.float64)
    # Nuclear-encoded matrix/IMM substrates depend on TIM23 translocation
    nuc_gated = np.asarray(nuc_mito_interior_mask, dtype=bool).copy()
    if len(tim23_indices) > 0:
        # TIM23 subunits themselves use carrier/SAM insertion rather than self-gating
        nuc_gated[tim23_indices] = False
    m[nuc_gated] = c_tim
    # mtDNA-encoded respiratory core subunits depend on both mitoribosome translation and imported assembly partners
    mt_mask = np.asarray(mtdna_encoded_mask, dtype=bool)
    m[mt_mask] = max(c_floor, c_tim * c_mt)
    return m, c_tim, c_mt


def build_sustained_chronic_driving_current(
    K_ab1_clr: np.ndarray,
    K_ebi_clr: np.ndarray,
    y_obs: np.ndarray,
    rna_state_ot: np.ndarray,
    ebi_classes: list[dict[str, Any]],
    mito_interior_mask: np.ndarray,
    nuc_mito_interior_mask: np.ndarray,
    mtdna_encoded_mask: np.ndarray,
    c_tim23: float,
    c_mitoribo: float,
    lambda_ebi_acute: float = 0.50,
    orphan_clearance_weight: float = 1.0,
    isr_maturation_gain: float = 0.35,
    biogenesis_choke_weight: float = 0.35,
) -> np.ndarray:
    """Construct the CLR-centered chronic driving current `j_eff(C_TIM23, C_mitoribo)`.

    Boundary guarantee:
      When `lambda_ebi_inf == lambda_ebi_acute`, `orphan_clearance_weight == 0`,
      `isr_maturation_gain == 0`, and `biogenesis_choke_weight == 0`, `j_eff` equals
      `-(K_ab1_clr + lambda_ebi_acute * K_ebi_clr) @ y_obs_clr`, recovering the
      exact acute state `y_inf == y_obs_clr` identically!
    """
    y0 = np.asarray(y_obs, dtype=np.float64).ravel()
    y0_clr = y0 - float(np.mean(y0))
    rna = np.asarray(rna_state_ot, dtype=np.float64).ravel()

    # 1. Base acute force decomposed into manifold stiffness + transient complex-fracture lag
    j_ab1_base = -(K_ab1_clr @ y0_clr)
    j_fracture_lag = -float(lambda_ebi_acute) * (K_ebi_clr @ y0_clr)

    # Under orphan_clearance_weight in [0, 1]:
    #   - At 0.0: retains acute transient fracture lag (reproducing y_obs at lambda_ebi_acute).
    #   - At 1.0: clears transient orphan upward lag and enforces Liebig orphan degradation
    #     so unpartnered excess subunits inside depleted mitochondrial complexes relax downward
    #     toward their cleaved partners rather than pulling cleaved subunits upward.
    j_orphan = np.zeros_like(y0_clr)
    for c_info in ebi_classes:
        idx = c_info["indices"]
        if float(np.mean(mito_interior_mask[idx])) < 0.5:
            continue
        sub_y = y0_clr[idx]
        mean_y = float(np.mean(sub_y))
        lim_y = smooth_liebig_softmin(sub_y, beta=3.0)
        # If complex is depleted and internally fractured (lim_y < mean_y < -0.15),
        # orphan quality-control proteases clear excess unpartnered subunits toward lim_y.
        if mean_y < -0.10 and lim_y < mean_y:
            diag_local = np.diag(K_ab1_clr)[idx]
            j_orphan[idx] = np.maximum(0.0, mean_y - lim_y) * diag_local * 0.55

    j_proteolysis = (
        j_ab1_base
        + (1.0 - float(orphan_clearance_weight)) * j_fracture_lag
        + float(orphan_clearance_weight) * j_orphan
    )

    # 2. Translational maturation of nuclear ATF4/ISR transcriptional response:
    #    Cytosolic induced mRNAs translate freely (gate = 1.0); mitochondrial nuclear-encoded
    #    mRNAs are throttled at the TIM23 import pore by `c_tim23`.
    imp_gate_vec = np.where(mito_interior_mask, float(c_tim23), 1.0)
    rna_effective = imp_gate_vec * rna
    rna_eff_clr = rna_effective - float(np.mean(rna_effective))
    j_isr_mature = -float(isr_maturation_gain) * (K_ab1_clr @ rna_eff_clr)

    # 3. Secondary chronic biogenesis/import supply choke (`Delta ln k_import/trans <= 0`):
    supply_log_shift = np.zeros_like(y0_clr)
    supply_log_shift[np.asarray(nuc_mito_interior_mask, dtype=bool)] = np.log(max(float(c_tim23), 1e-6))
    supply_log_shift[np.asarray(mtdna_encoded_mask, dtype=bool)] = np.log(
        max(float(c_tim23) * float(c_mitoribo), 1e-6)
    )
    supply_clr = supply_log_shift - float(np.mean(supply_log_shift))
    j_choke = -float(biogenesis_choke_weight) * (K_ab1_clr @ supply_clr)

    j_tot = j_proteolysis + j_isr_mature + j_choke
    return j_tot - float(np.mean(j_tot))


def solve_exact_schur_constrained_equilibrium(
    omega_ab1_ilr: np.ndarray,
    pi_ebi_ilr: np.ndarray,
    psi_full: np.ndarray,
    j_eff_clr: np.ndarray,
) -> np.ndarray:
    """Analytical `lambda_EBI -> inf` constrained equilibrium `z* in Im(Pi_EBI)` solving
    `min_{z in Im(Pi_EBI)} 0.5 * z^T Omega_AB1 z + (Psi j_eff)^T z`.
    """
    # Extract orthonormal basis Q of Im(Pi_EBI) (eigenvalues == 1 of symmetric projector Pi_EBI)
    evals, evecs = scipy.linalg.eigh(pi_ebi_ilr)
    Q = evecs[:, evals > 0.5]  # (D-1, D-1-p)
    om_red = Q.T @ omega_ab1_ilr @ Q
    rhs_red = -(Q.T @ (psi_full @ j_eff_clr))
    c_fac, low = scipy.linalg.cho_factor(om_red, check_finite=False)
    w_star = scipy.linalg.cho_solve((c_fac, low), rhs_red, check_finite=False)
    z_star = Q @ w_star
    return psi_full.T @ z_star


def solve_chronic_sustained_equilibrium_and_trajectory(
    omega_ab1_ilr: np.ndarray,
    u_ebi_ilr: np.ndarray,
    psi_full: np.ndarray,
    y_obs: np.ndarray,
    rna_state_ot: np.ndarray,
    ebi_classes: list[dict[str, Any]],
    mito_interior_mask: np.ndarray,
    nuc_mito_interior_mask: np.ndarray,
    mtdna_encoded_mask: np.ndarray,
    tim23_indices: np.ndarray,
    mitoribo_indices: np.ndarray,
    lambda_ebi_acute: float = 0.50,
    lambda_ebi_chronic: float = 12.0,
    kappa_imp: float = float(np.log(2.0)),
    kappa_mt: float = float(np.log(2.0)),
    orphan_clearance_weight: float = 1.0,
    isr_maturation_gain: float = 0.35,
    biogenesis_choke_weight: float = 0.35,
    t_max: float = 95.0,
    n_time_points: int = 140,
) -> ChronicEquilibriumResult:
    """Solve both the self-consistent chronic fixed point `y_inf^(chronic)` and the
    continuous-time simplex trajectory `dz/dt = -G_ILR(z) [Omega_chronic z + Psi j_chronic(z)]`.
    """
    d_minus_1, d_total = psi_full.shape
    y0 = np.asarray(y_obs, dtype=np.float64).ravel()
    y0_clr = y0 - float(np.mean(y0))
    z0 = psi_full @ y0_clr

    p_proj_ilr = u_ebi_ilr @ u_ebi_ilr.T  # I - Pi_EBI
    pi_ebi_ilr = np.eye(d_minus_1, dtype=np.float64) - p_proj_ilr

    K_ab1_clr = psi_full.T @ omega_ab1_ilr @ psi_full
    K_ebi_clr = psi_full.T @ p_proj_ilr @ psi_full

    omega_chronic_ilr = 0.5 * (
        (omega_ab1_ilr + float(lambda_ebi_chronic) * p_proj_ilr)
        + (omega_ab1_ilr + float(lambda_ebi_chronic) * p_proj_ilr).T
    )
    c_om, low_om = scipy.linalg.cho_factor(omega_chronic_ilr, check_finite=False)

    # 1. Damped fixed-point contraction on (C_TIM23, C_mitoribo)
    c_tim, c_mt = compute_biogenesis_gate_capacities(
        y0_clr, tim23_indices, mitoribo_indices, kappa_imp=kappa_imp, kappa_mt=kappa_mt
    )
    fp_iters = 0
    z_fp = z0.copy()
    j_fp = np.zeros(d_total, dtype=np.float64)
    for it in range(1, 80):
        fp_iters = it
        j_fp = build_sustained_chronic_driving_current(
            K_ab1_clr,
            K_ebi_clr,
            y0_clr,
            rna_state_ot,
            ebi_classes,
            mito_interior_mask,
            nuc_mito_interior_mask,
            mtdna_encoded_mask,
            c_tim23=c_tim,
            c_mitoribo=c_mt,
            lambda_ebi_acute=lambda_ebi_acute,
            orphan_clearance_weight=orphan_clearance_weight,
            isr_maturation_gain=isr_maturation_gain,
            biogenesis_choke_weight=biogenesis_choke_weight,
        )
        z_cand = scipy.linalg.cho_solve((c_om, low_om), -(psi_full @ j_fp), check_finite=False)
        y_cand = psi_full.T @ z_cand
        c_tim_new, c_mt_new = compute_biogenesis_gate_capacities(
            y_cand, tim23_indices, mitoribo_indices, kappa_imp=kappa_imp, kappa_mt=kappa_mt
        )
        err = max(abs(c_tim_new - c_tim), abs(c_mt_new - c_mt), float(np.max(np.abs(z_cand - z_fp))))
        c_tim = 0.65 * c_tim_new + 0.35 * c_tim
        c_mt = 0.65 * c_mt_new + 0.35 * c_mt
        z_fp = z_cand
        if err < 1e-12:
            break

    y_chronic_inf = psi_full.T @ z_fp
    y_schur_inf = solve_exact_schur_constrained_equilibrium(
        omega_ab1_ilr, pi_ebi_ilr, psi_full, j_fp
    )

    # 2. Continuous-time ODE integration on ILR simplex coordinates
    def _rhs_chronic(_t: float, z_vec: np.ndarray) -> np.ndarray:
        y_curr = psi_full.T @ z_vec
        m_vec, ct_curr, cm_curr = build_node_mobility_vector(
            y_curr,
            nuc_mito_interior_mask,
            mtdna_encoded_mask,
            tim23_indices,
            mitoribo_indices,
            kappa_imp=kappa_imp,
            kappa_mt=kappa_mt,
        )
        j_curr = build_sustained_chronic_driving_current(
            K_ab1_clr,
            K_ebi_clr,
            y0_clr,
            rna_state_ot,
            ebi_classes,
            mito_interior_mask,
            nuc_mito_interior_mask,
            mtdna_encoded_mask,
            c_tim23=ct_curr,
            c_mitoribo=cm_curr,
            lambda_ebi_acute=lambda_ebi_acute,
            orphan_clearance_weight=orphan_clearance_weight,
            isr_maturation_gain=isr_maturation_gain,
            biogenesis_choke_weight=biogenesis_choke_weight,
        )
        grad_z = (omega_chronic_ilr @ z_vec) + (psi_full @ j_curr)
        grad_clr = psi_full.T @ grad_z
        return -(psi_full @ (m_vec * grad_clr))

    if float(t_max) > 25.0 and int(n_time_points) >= 40:
        n_early = int(round(0.75 * int(n_time_points)))
        n_late = int(n_time_points) - n_early + 1
        t_eval = np.concatenate([
            np.linspace(0.0, 24.0, n_early, endpoint=False),
            np.linspace(24.0, float(t_max), n_late),
        ])
    else:
        t_eval = np.linspace(0.0, float(t_max), int(n_time_points))
    sol = scipy.integrate.solve_ivp(
        _rhs_chronic,
        (0.0, float(t_max)),
        z0,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"Chronic ODE integration failed: {sol.message}")

    z_traj = sol.y.T  # (T, D-1)
    y_traj = z_traj @ psi_full  # (T, D)

    c_tim_tr = np.zeros(len(t_eval), dtype=np.float64)
    c_mt_tr = np.zeros(len(t_eval), dtype=np.float64)
    lyap_tr = np.zeros(len(t_eval), dtype=np.float64)
    frac_tr = np.zeros(len(t_eval), dtype=np.float64)
    psi_j_fp = psi_full @ j_fp

    for k in range(len(t_eval)):
        yk = y_traj[k]
        zk = z_traj[k]
        c_tim_tr[k], c_mt_tr[k] = compute_biogenesis_gate_capacities(
            yk, tim23_indices, mitoribo_indices, kappa_imp=kappa_imp, kappa_mt=kappa_mt
        )
        # Quadratic Lyapunov distance to self-consistent chronic attractor: 0.5 * (z - z*)^T Omega (z - z*)
        dz = zk - z_fp
        lyap_tr[k] = 0.5 * float(dz @ (omega_chronic_ilr @ dz))
        uz_ebi = u_ebi_ilr.T @ zk
        frac_tr[k] = float(np.dot(uz_ebi, uz_ebi))

    closure_err = float(np.max(np.abs(y_traj.sum(axis=1))))
    ode_fp_diff = float(np.max(np.abs(y_traj[-1] - y_chronic_inf)))

    return ChronicEquilibriumResult(
        t_grid=t_eval,
        y_traj_clr=y_traj,
        y_chronic_inf=y_chronic_inf,
        y_schur_exact_inf=y_schur_inf,
        c_tim23_traj=c_tim_tr,
        c_mitoribo_traj=c_mt_tr,
        lyapunov_energy_traj=lyap_tr,
        stoich_fracture_traj=frac_tr,
        max_simplex_closure_err=closure_err,
        ode_vs_fixed_point_max_diff=ode_fp_diff,
        fixed_point_iters=fp_iters,
    )


def _extract_half_recovery_times(t_grid: np.ndarray, y_traj: np.ndarray) -> np.ndarray:
    """Compute exact linearly interpolated pseudotime `t_50` where `|y_i(t)| <= 0.5 * |y_i(0)|`."""
    n_t, d_total = y_traj.shape
    y0_abs = np.abs(y_traj[0])
    t50 = np.full(d_total, np.nan, dtype=np.float64)
    abs_traj = np.abs(y_traj)

    for i in range(d_total):
        if y0_abs[i] < 0.05:
            continue
        thresh = 0.5 * y0_abs[i]
        crossed = np.flatnonzero(abs_traj[:, i] <= thresh)
        if crossed.size == 0:
            t50[i] = float(t_grid[-1])
        else:
            k = int(crossed[0])
            if k == 0:
                t50[i] = 0.0
            else:
                a0 = float(abs_traj[k - 1, i])
                a1 = float(abs_traj[k, i])
                frac = (a0 - thresh) / max(a0 - a1, 1e-15)
                t50[i] = float(t_grid[k - 1] + np.clip(frac, 0.0, 1.0) * (t_grid[k] - t_grid[k - 1]))
    return t50


def solve_post_washout_recovery_and_hysteresis(
    omega_homeo_ilr: np.ndarray,
    psi_full: np.ndarray,
    y_obs: np.ndarray,
    nuc_mito_interior_mask: np.ndarray,
    mtdna_encoded_mask: np.ndarray,
    tim23_indices: np.ndarray,
    mitoribo_indices: np.ndarray,
    kappa_imp: float = float(np.log(2.0)),
    kappa_mt: float = float(np.log(2.0)),
    t_max: float = 24.0,
    n_time_points: int = 160,
) -> WashoutRecoveryResult:
    """Integrate Post-Washout Homeostatic Recovery (`j_ClpP = 0`) comparing nonlinear
    `TIM23`/mitoribosome-gated flow against un-gated linear Markov decay.
    """
    y0 = np.asarray(y_obs, dtype=np.float64).ravel()
    y0_clr = y0 - float(np.mean(y0))
    z0 = psi_full @ y0_clr
    if float(t_max) > 25.0 and int(n_time_points) >= 40:
        n_early = int(round(0.75 * int(n_time_points)))
        n_late = int(n_time_points) - n_early + 1
        t_eval = np.concatenate([
            np.linspace(0.0, 24.0, n_early, endpoint=False),
            np.linspace(24.0, float(t_max), n_late),
        ])
    else:
        t_eval = np.linspace(0.0, float(t_max), int(n_time_points))

    # 1. Exact un-gated linear Markov semigroup: z_lin(t) = exp(-t * Omega_homeo) z0
    evals_h, evecs_h = scipy.linalg.eigh(omega_homeo_ilr)
    z0_eig = evecs_h.T @ z0
    exp_factors = np.exp(-np.outer(t_eval, np.maximum(evals_h, 1e-12)))  # (T, D-1)
    z_lin_traj = (exp_factors * z0_eig[None, :]) @ evecs_h.T
    y_lin_traj = z_lin_traj @ psi_full

    # 2. Nonlinear biogenesis-gated recovery ODE: dz/dt = -G_ILR(z) * Omega_homeo * z
    def _rhs_washout(_t: float, z_vec: np.ndarray) -> np.ndarray:
        y_curr = psi_full.T @ z_vec
        m_vec, _, _ = build_node_mobility_vector(
            y_curr,
            nuc_mito_interior_mask,
            mtdna_encoded_mask,
            tim23_indices,
            mitoribo_indices,
            kappa_imp=kappa_imp,
            kappa_mt=kappa_mt,
        )
        grad_z = omega_homeo_ilr @ z_vec
        grad_clr = psi_full.T @ grad_z
        return -(psi_full @ (m_vec * grad_clr))

    sol = scipy.integrate.solve_ivp(
        _rhs_washout,
        (0.0, float(t_max)),
        z0,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"Post-washout ODE integration failed: {sol.message}")

    z_gat_traj = sol.y.T
    y_gat_traj = z_gat_traj @ psi_full

    c_tim_tr = np.zeros(len(t_eval), dtype=np.float64)
    c_mt_tr = np.zeros(len(t_eval), dtype=np.float64)
    lyap_tr = np.zeros(len(t_eval), dtype=np.float64)

    for k in range(len(t_eval)):
        yk = y_gat_traj[k]
        zk = z_gat_traj[k]
        c_tim_tr[k], c_mt_tr[k] = compute_biogenesis_gate_capacities(
            yk, tim23_indices, mitoribo_indices, kappa_imp=kappa_imp, kappa_mt=kappa_mt
        )
        lyap_tr[k] = 0.5 * float(zk @ (omega_homeo_ilr @ zk))

    t50_gat = _extract_half_recovery_times(t_eval, y_gat_traj)
    t50_lin = _extract_half_recovery_times(t_eval, y_lin_traj)
    with np.errstate(divide="ignore", invalid="ignore"):
        h_lag = np.where(np.isfinite(t50_gat) & (t50_lin > 1e-9), t50_gat / t50_lin, np.nan)

    closure_err = max(
        float(np.max(np.abs(y_gat_traj.sum(axis=1)))),
        float(np.max(np.abs(y_lin_traj.sum(axis=1)))),
    )

    return WashoutRecoveryResult(
        t_grid=t_eval,
        y_gated_traj_clr=y_gat_traj,
        y_linear_traj_clr=y_lin_traj,
        c_tim23_traj=c_tim_tr,
        c_mitoribo_traj=c_mt_tr,
        lyapunov_homeo_traj=lyap_tr,
        t50_gated=t50_gat,
        t50_linear=t50_lin,
        hysteresis_lag_ratio=h_lag,
        max_simplex_closure_err=closure_err,
    )
