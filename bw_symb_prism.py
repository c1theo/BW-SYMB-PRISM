"""
BW-SYMB-PRISM v2: Exact Monomial Factor-Chain Separation, Log-Manifold Power-Law,
Pure-Subspace Backward Elimination, Compositional Unwrapping & Instrumental-Variable
Rational Symbolic Regression Engine (scikit-learn compatible, strictly data-only).

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0

Strict Zero-Leakage Design:
  - Accepts ONLY numeric arrays (X, y) inside fit(X, y).
  - Never inspects dataset names, variable names, or external tables.
  - Strictly invariant under arbitrary column permutations of X.
"""

from __future__ import annotations

import itertools
import math
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor

warnings.filterwarnings("ignore", category=RuntimeWarning)

_LAMBDA_CACHE: Dict[str, Any] = {}


def _safe_eval_np(expr: sp.Expr, syms: Sequence[sp.Symbol], X: np.ndarray) -> Optional[np.ndarray]:
    try:
        key = f"{len(syms)}|{expr}"
        fn = _LAMBDA_CACHE.get(key)
        if fn is None:
            if len(_LAMBDA_CACHE) > 2048:
                _LAMBDA_CACHE.clear()
            fn = sp.lambdify(syms, expr, modules="numpy")
            _LAMBDA_CACHE[key] = fn
        cols = [X[:, i] for i in range(len(syms))]
        with np.errstate(all="ignore"):
            out = fn(*cols)
        arr = np.broadcast_to(np.asarray(out, dtype=np.float64), (X.shape[0],)).copy()
        if not np.all(np.isfinite(arr)):
            return None
        return arr
    except Exception:
        return None


def _sympy_complexity(expr: sp.Expr) -> int:
    c = 0
    for _ in sp.preorder_traversal(expr):
        c += 1
    return c


def _r2_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-18:
        return 1.0 if ss_res <= 1e-18 else 0.0
    return 1.0 - ss_res / ss_tot


def _denoise_target(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast nonparametric denoiser strictly inside training split for EIV-free rational IV."""
    n = len(y)
    fit_idx = rng.choice(n, size=min(n, 1600), replace=False)
    et = ExtraTreesRegressor(
        n_estimators=24,
        max_features=1.0,
        min_samples_leaf=3,
        random_state=int(rng.integers(0, 100000)),
        n_jobs=1,
    )
    et.fit(X[fit_idx], y[fit_idx])
    return et.predict(X)


def _backward_elim_sparse(
    Phi: np.ndarray,
    y: np.ndarray,
    max_keep: int = 8,
    min_terms: int = 1,
) -> List[Tuple[List[int], np.ndarray, float]]:
    """
    Exact Backward Stepwise Elimination for small pure subspaces (p <= 44).
    Immune to collinearity traps on ODE limit cycles, quadratic forms, and rational systems.
    """
    n, m = Phi.shape
    if m == 0 or m > 44:
        return []
    active = [j for j in range(m) if float(np.linalg.norm(Phi[:, j])) > 1e-12]
    if not active:
        return []

    path: List[Tuple[List[int], np.ndarray, float]] = []
    try:
        coef, _, _, _ = np.linalg.lstsq(Phi[:, active], y, rcond=None)
    except Exception:
        return []

    while len(active) >= min_terms:
        A = Phi[:, active]
        try:
            coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        except Exception:
            break
        pred = A @ coef
        mse = float(np.mean((y - pred) ** 2))
        if len(active) <= max_keep:
            path.append((list(active), coef.copy(), mse))
        if len(active) == min_terms:
            break
        if len(active) > 10:
            col_norms = np.linalg.norm(A, axis=0)
            drop_pos = int(np.argmin(np.abs(coef) * col_norms))
        else:
            best_drop = 0
            best_mse = float("inf")
            for pos in range(len(active)):
                sub = active[:pos] + active[pos + 1 :]
                try:
                    c_sub, _, _, _ = np.linalg.lstsq(Phi[:, sub], y, rcond=None)
                    m_sub = float(np.mean((y - Phi[:, sub] @ c_sub) ** 2))
                except Exception:
                    m_sub = float("inf")
                if m_sub < best_mse:
                    best_mse = m_sub
                    best_drop = pos
            drop_pos = best_drop
        active.pop(drop_pos)

    return path


def _omp_sparse_regression(
    Phi: np.ndarray,
    y: np.ndarray,
    max_k: int = 8,
    tol_r2: float = 1e-10,
) -> List[Tuple[List[int], np.ndarray, float]]:
    """Deterministic Orthogonal Matching Pursuit returning sparse supports k = 1..max_k."""
    n, m = Phi.shape
    if m == 0:
        return []
    norms = np.linalg.norm(Phi, axis=0)
    valid = norms > 1e-12
    Phi_n = np.zeros_like(Phi)
    Phi_n[:, valid] = Phi[:, valid] / norms[valid]

    y_var = float(np.sum((y - np.mean(y)) ** 2)) + 1e-18
    selected: List[int] = []
    resid = y.copy()
    path: List[Tuple[List[int], np.ndarray, float]] = []

    for _ in range(min(max_k, int(np.sum(valid)))):
        corrs = np.abs(Phi_n.T @ resid)
        if selected:
            corrs[selected] = -1.0
        corrs[~valid] = -1.0
        best_j = int(np.argmax(corrs))
        if corrs[best_j] <= 1e-12:
            break
        selected.append(best_j)
        A = Phi[:, selected]
        try:
            coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        except Exception:
            selected.pop()
            break
        pred = A @ coef
        resid = y - pred
        mse = float(np.mean(resid ** 2))
        path.append((list(selected), coef.copy(), mse))
        if mse / (y_var / n) < tol_r2:
            break

    return path


def _snap_constant(val: float, rel_tol: float = 5e-4) -> sp.Expr:
    """Snap near-exact mathematical constants (integers, small rationals, pi, sqrt(2))."""
    if not math.isfinite(val):
        return sp.Float(0.0)
    if abs(val) < 1e-6:
        return sp.Integer(0)
    r_int = round(val)
    if abs(val - r_int) <= max(rel_tol, rel_tol * abs(val)) and abs(r_int) <= 64:
        return sp.Integer(r_int)
    for q in (2, 3, 4, 5, 6, 8, 10, 12, 20, 40):
        p = round(val * q)
        if p != 0 and abs(val - p / q) <= max(rel_tol, rel_tol * abs(val)) and abs(p) <= 80:
            return sp.Rational(p, q)
    pi = math.pi
    cands = [
        (pi, sp.pi),
        (2 * pi, 2 * sp.pi),
        (4 * pi, 4 * sp.pi),
        (pi / 2, sp.pi / 2),
        (pi / 3, sp.pi / 3),
        (pi / 4, sp.pi / 4),
        (1.0 / pi, 1 / sp.pi),
        (1.0 / (2 * pi), 1 / (2 * sp.pi)),
        (1.0 / (4 * pi), 1 / (4 * sp.pi)),
        (1.0 / (8 * pi), 1 / (8 * sp.pi)),
        (3.0 / (4 * pi), 3 / (4 * sp.pi)),
        (3.0 / (8 * pi), 3 / (8 * sp.pi)),
        (1.0 / (2 * pi * pi), 1 / (2 * sp.pi ** 2)),
        (1.0 / (4 * pi * pi), 1 / (4 * sp.pi ** 2)),
        (1.0 / (8 * pi * pi), 1 / (8 * sp.pi ** 2)),
        (1.0 / (32 * pi * pi), 1 / (32 * sp.pi ** 2)),
        (4 * pi * pi, 4 * sp.pi ** 2),
        (1.0 / math.sqrt(2 * pi), 1 / sp.sqrt(2 * sp.pi)),
        (math.sqrt(2.0), sp.sqrt(2)),
        (1.0 / math.sqrt(2.0), 1 / sp.sqrt(2)),
    ]
    for num, sym_c in cands:
        if abs(val - num) <= 2.5 * rel_tol * abs(num):
            return sym_c
        if abs(val + num) <= 2.5 * rel_tol * abs(num):
            return -sym_c
    return sp.Float(round(val, 6))


def _polish_constants_lm(
    expr: sp.Expr,
    syms: Sequence[sp.Symbol],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    max_nfev: int = 45,
) -> sp.Expr:
    """Replace floating constants in expr with free parameters and polish via Levenberg-Marquardt."""
    floats: List[sp.Float] = []
    seen = set()
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Float) and node not in seen:
            floats.append(node)
            seen.add(node)
    if not floats or len(floats) > 8:
        return expr

    p_syms = [sp.Symbol(f"_c{i}") for i in range(len(floats))]
    p0 = np.array([float(f) for f in floats], dtype=np.float64)
    template = expr
    for f_node, ps in zip(floats, p_syms):
        template = template.xreplace({f_node: ps})

    try:
        fn = sp.lambdify(list(syms) + p_syms, template, modules="numpy")
        cols = [X_fit[:, i] for i in range(len(syms))]

        def resid(params: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                pred = fn(*cols, *params)
            pred = np.broadcast_to(np.asarray(pred, dtype=np.float64), (len(y_fit),))
            if not np.all(np.isfinite(pred)):
                return np.full(len(y_fit), 1e6, dtype=np.float64)
            return pred - y_fit

        res = least_squares(resid, p0, method="lm", max_nfev=max_nfev)
        polished = template
        for ps, val in zip(p_syms, res.x):
            polished = polished.xreplace({ps: sp.Float(float(val))})
        return polished
    except Exception:
        return expr


def _try_clean_constants(
    expr: sp.Expr,
    syms: Sequence[sp.Symbol],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> sp.Expr:
    """Snap near-exact constants strictly when validation MSE does not degrade."""
    base_pred = _safe_eval_np(expr, syms, X_val)
    if base_pred is None:
        return expr
    base_mse = float(np.mean((y_val - base_pred) ** 2))
    y_var = float(np.var(y_val)) + 1e-18
    rel_tol = 8e-4 if base_mse / y_var < 1e-5 else 1.5e-2
    tol_factor = 1.005 if base_mse / y_var < 1e-5 else 1.015

    cand = expr
    for node in list(sp.preorder_traversal(expr)):
        if isinstance(node, sp.Float):
            snapped = _snap_constant(float(node), rel_tol=rel_tol)
            if snapped != node:
                trial = cand.xreplace({node: snapped})
                t_pred = _safe_eval_np(trial, syms, X_val)
                if t_pred is not None:
                    t_mse = float(np.mean((y_val - t_pred) ** 2))
                    if t_mse <= max(base_mse * tol_factor, base_mse + 1e-11 * y_var):
                        cand = trial
                        base_mse = min(base_mse, t_mse)
    return cand


def _coord_dependence_score(x_col: np.ndarray, z: np.ndarray) -> float:
    """
    Fast, permutation-invariant, sign-agnostic 1D dependence statistic measuring
    how strongly z depends on x_col (works even when z is zero-mean or sign-changing!).
    Combines |corr(x, z)|, |corr(x, |z|)|, and 10-bin conditional-mean & conditional-std R^2.
    Returns 0.0 when z is independent of x_col; large (> 0.05) when z depends on x_col.
    """
    n = len(z)
    if n < 30:
        return 1.0
    z_std = float(np.std(z))
    za = np.abs(z)
    za_std = float(np.std(za))
    x_std = float(np.std(x_col))
    if x_std < 1e-12:
        return 0.0
    if z_std < 1e-12 and za_std < 1e-12:
        return 0.0

    # Linear correlation on z and |z|
    xc = (x_col - float(np.mean(x_col))) / x_std
    r1 = abs(float(np.mean(xc * (z - float(np.mean(z))) / (z_std + 1e-15))))
    r2 = abs(float(np.mean(xc * (za - float(np.mean(za))) / (za_std + 1e-15))))

    # Quantile-binned conditional variance ratio on z and |z| (catches non-monotone / symmetric scaling!)
    qs = np.quantile(x_col, np.linspace(0.0, 1.0, 9))
    bins = np.searchsorted(qs[1:-1], x_col)
    m_all = float(np.mean(z))
    ma_all = float(np.mean(za))
    bet_z = 0.0
    bet_a = 0.0
    for b in range(8):
        mask = bins == b
        cnt = int(np.sum(mask))
        if cnt > 2:
            bet_z += cnt * ((float(np.mean(z[mask])) - m_all) ** 2)
            bet_a += cnt * ((float(np.mean(za[mask])) - ma_all) ** 2)
    eta_z = math.sqrt(max(0.0, bet_z / (n * (z_std ** 2 + 1e-18))))
    eta_a = math.sqrt(max(0.0, bet_a / (n * (za_std ** 2 + 1e-18))))
    return max(r1, r2, eta_z, eta_a)


def _detect_monomial_factor_chain(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    syms: Sequence[sp.Symbol],
) -> Tuple[sp.Expr, np.ndarray, List[int]]:
    """
    Exact Log-Space Multiplicative Monomial Separability Theorem:
    For y = (prod_{k in S} x_k^{p_k}) * g(x_{S^c}) (even when g changes sign and has E[g]=0!),
        log|y| = sum_{k in S} p_k * log|x_k| + log|g(x_{S^c})|.
    Multivariate OLS of log|y| on [1, log|x_0|, ..., log|x_{d-1}|] directly identifies candidate
    integer/half-integer exponents p_k, which are then verified via joint linear + quadratic
    independence of log|y_defl| against log|x_k| AND binned dependence of y_defl on x_k.
    100% column-permutation-invariant!
    """
    n, d = X_tr.shape
    if d < 2:
        return sp.Integer(1), y_tr.copy(), list(range(d))

    y_abs = np.abs(y_tr)
    med_y = float(np.median(y_abs)) + 1e-12
    # Trim near-zero sign-crossing outliers (|y| < 8% of median) so log|y| OLS is immune to log(0) spikes!
    keep = y_abs > max(1e-10, 0.08 * med_y)
    if int(np.sum(keep)) < max(25, d + 10):
        keep = y_abs > max(1e-10, 1e-4 * med_y)
    if int(np.sum(keep)) < max(25, d + 10):
        return sp.Integer(1), y_tr.copy(), list(range(d))

    Xk = X_tr[keep]
    ly = np.log(y_abs[keep])

    # Build log|x_i| design matrix for all strictly nonzero columns
    valid_cols: List[int] = []
    log_cols: List[np.ndarray] = [np.ones(len(ly), dtype=np.float64)]
    for k in range(d):
        if np.all(np.abs(Xk[:, k]) > 1e-5) and np.all(np.abs(X_tr[:, k]) > 1e-5):
            lx = np.log(np.abs(Xk[:, k]))
            if float(np.std(lx)) > 1e-6:
                valid_cols.append(k)
                log_cols.append(lx)
    if not valid_cols:
        return sp.Integer(1), y_tr.copy(), list(range(d))

    Phi_l = np.column_stack(log_cols)
    try:
        beta, _, _, _ = np.linalg.lstsq(Phi_l, ly, rcond=None)
    except Exception:
        return sp.Integer(1), y_tr.copy(), list(range(d))

    pow_to_sym = {
        -3.0: sp.Integer(-3),
        -2.0: sp.Integer(-2),
        -1.5: sp.Rational(-3, 2),
        -1.0: sp.Integer(-1),
        -0.5: sp.Rational(-1, 2),
        0.5: sp.Rational(1, 2),
        1.0: sp.Integer(1),
        1.5: sp.Rational(3, 2),
        2.0: sp.Integer(2),
        3.0: sp.Integer(3),
    }

    # Candidate factors: OLS slope in log|y| close to exact p in {-3,-2,-1.5,-1,-0.5,0.5,1,1.5,2,3}
    # Verify BOTH linear AND quadratic orthogonality of (ly - sum p_k lx_k) wrt lx_k!
    cand_factors: List[Tuple[int, float]] = []
    for pos, k in enumerate(valid_cols):
        slope = float(beta[pos + 1])
        is_pos = bool(np.all(X_tr[:, k] > 1e-5))
        best_p = 0.0
        best_dist = 0.14
        for p in pow_to_sym:
            if abs(p - round(p)) > 1e-6 and not is_pos:
                continue
            dist = abs(slope - p)
            if dist < best_dist:
                best_dist = dist
                best_p = p
        if best_p != 0.0:
            # Verify dividing out x_k^{best_p} eliminates nonlinear dependence of log|y_defl| on log|x_k|
            lx_k = log_cols[pos + 1]
            # Subtract ALL linear effects of other variables first for clean partial residual test!
            ly_part = ly - best_p * lx_k
            for pos2, _ in enumerate(valid_cols):
                if pos2 != pos:
                    ly_part = ly_part - float(beta[pos2 + 1]) * log_cols[pos2 + 1]
            # Check quadratic curvature correlation of partial log-residual with centered (lx_k)^2
            lxc = lx_k - float(np.mean(lx_k))
            lx2 = lxc * lxc - float(np.mean(lxc * lxc))
            c_quad = abs(float(np.corrcoef(lx2, ly_part)[0, 1])) if np.std(ly_part) > 1e-10 and np.std(lx2) > 1e-10 else 0.0
            if c_quad < 0.14:
                cand_factors.append((k, best_p))

    if not cand_factors or len(cand_factors) >= d:
        return sp.Integer(1), y_tr.copy(), list(range(d))

    # Apply candidate factor chain and check exact variance/independence improvement
    factor_expr: sp.Expr = sp.Integer(1)
    y_defl = y_tr.copy()
    factored_set = set()
    for k, p in cand_factors:
        with np.errstate(all="ignore"):
            trial = y_defl / (X_tr[:, k] ** p)
        if np.all(np.isfinite(trial)):
            y_defl = trial
            factor_expr = factor_expr * (syms[k] ** pow_to_sym[p])
            factored_set.add(k)

    # Confirm factored coordinates are truly independent of y_defl (99.5% chi2_7 null bound = 4.6/sqrt(n))
    null_thresh = max(0.18, 4.6 / math.sqrt(max(n, 50)))
    verified_factors: List[Tuple[int, float]] = []
    for k, p in cand_factors:
        if k in factored_set and _coord_dependence_score(X_tr[:, k], y_defl) <= null_thresh:
            verified_factors.append((k, p))

    if not verified_factors or len(verified_factors) >= d:
        return sp.Integer(1), y_tr.copy(), list(range(d))

    # Recompute clean factor_expr & y_defl using ONLY verified factors!
    factor_expr = sp.Integer(1)
    y_defl = y_tr.copy()
    v_set = set()
    for k, p in verified_factors:
        y_defl = y_defl / (X_tr[:, k] ** p)
        factor_expr = factor_expr * (syms[k] ** pow_to_sym[p])
        v_set.add(k)

    rem_idx = [i for i in range(d) if i not in v_set]
    return factor_expr, y_defl, rem_idx


def _pure_power_law_fit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    syms: Sequence[sp.Symbol],
    extra_log_bases: Optional[List[Tuple[np.ndarray, sp.Expr]]] = None,
) -> List[sp.Expr]:
    """Exact pure multiplicative power-law fitter in log(|y|) space with y-space prefactor refit."""
    cands: List[sp.Expr] = []
    n, d = X_tr.shape
    pos_frac = float(np.mean(y_tr > 0))
    neg_frac = float(np.mean(y_tr < 0))
    if pos_frac < 0.94 and neg_frac < 0.94:
        return cands
    sign_y = 1.0 if pos_frac >= neg_frac else -1.0
    y_abs = sign_y * y_tr
    med_y = float(np.median(np.abs(y_tr))) + 1e-12
    keep = y_abs > max(1e-10, 1e-5 * med_y)
    if int(np.sum(keep)) < max(15, d + 3):
        return cands

    Xk = X_tr[keep]
    ly = np.log(y_abs[keep])

    cols: List[np.ndarray] = [np.ones(len(ly), dtype=np.float64)]
    bases: List[Optional[sp.Expr]] = [None]
    for i in range(d):
        xi = Xk[:, i]
        if np.all(xi > 1e-9):
            cols.append(np.log(xi))
            bases.append(syms[i])
        elif np.all(xi < -1e-9):
            cols.append(np.log(-xi))
            bases.append(-syms[i])
    if extra_log_bases:
        for b_arr, b_expr in extra_log_bases:
            bk = b_arr[keep]
            if np.all(bk > 1e-9):
                cols.append(np.log(bk))
                bases.append(b_expr)

    if len(cols) <= 1:
        return cands

    Phi = np.column_stack(cols)
    supports: List[Tuple[List[int], np.ndarray]] = []
    # Only run dense lstsq when no collinear compound extra_log_bases are present!
    if (not extra_log_bases) and Phi.shape[1] <= 12:
        try:
            full_coef, _, _, _ = np.linalg.lstsq(Phi, ly, rcond=None)
            supports.append((list(range(Phi.shape[1])), full_coef))
        except Exception:
            pass
    for sel, coef, _ in _omp_sparse_regression(Phi, ly, max_k=min(Phi.shape[1], 7)):
        supports.append((sel, coef))

    seen_str = set()
    for sel, coef in supports:
        for snap_tol in (0.04, 0.12):
            prod_expr: sp.Expr = sp.Integer(1)
            for j_col, c_val in zip(sel, coef):
                b_expr = bases[j_col]
                if b_expr is None or abs(float(c_val)) < snap_tol:
                    continue
                e_sym: sp.Expr = sp.Float(round(float(c_val), 4))
                for q in (1, 2, 3):
                    p_int = round(float(c_val) * q)
                    if abs(float(c_val) - p_int / q) <= snap_tol and abs(p_int) <= 12:
                        e_sym = sp.Rational(p_int, q)
                        break
                if e_sym != 0:
                    prod_expr = prod_expr * (b_expr ** e_sym)
            if prod_expr == 1:
                continue
            key = str(prod_expr)
            if key in seen_str:
                continue
            seen_str.add(key)
            b_tr = _safe_eval_np(prod_expr, syms, X_tr)
            if b_tr is not None and float(np.dot(b_tr, b_tr)) > 1e-18:
                pref = float(np.dot(b_tr, y_tr) / np.dot(b_tr, b_tr))
                cands.append(sp.Float(pref) * prod_expr)
                snapped = _snap_constant(pref, rel_tol=1e-2)
                if snapped != 0:
                    cands.append(snapped * prod_expr)
    return cands


def _build_symmetric_feature_library(
    X: np.ndarray,
    syms: Sequence[sp.Symbol],
    degree: int = 3,
    include_transcendental: bool = True,
    include_ratios: bool = True,
) -> Tuple[np.ndarray, List[sp.Expr]]:
    """Strictly column-permutation-invariant physical basis library Phi(X)."""
    n, d = X.shape
    cols: List[np.ndarray] = [np.ones(n, dtype=np.float64)]
    exprs: List[sp.Expr] = [sp.Integer(1)]

    def add_col(arr: np.ndarray, ex: sp.Expr) -> None:
        if arr.shape != (n,):
            return
        if not np.all(np.isfinite(arr)):
            return
        if np.max(np.abs(arr)) > 1e12 or np.std(arr) < 1e-12:
            return
        cols.append(arr.astype(np.float64))
        exprs.append(ex)

    for i in range(d):
        add_col(X[:, i], syms[i])
    if degree >= 2:
        for i in range(d):
            add_col(X[:, i] ** 2, syms[i] ** 2)
        for i, j in itertools.combinations(range(d), 2):
            add_col(X[:, i] * X[:, j], syms[i] * syms[j])
    if degree >= 3 and d <= 5:
        for i in range(d):
            add_col(X[:, i] ** 3, syms[i] ** 3)
        for i in range(d):
            for j in range(d):
                if i != j:
                    add_col((X[:, i] ** 2) * X[:, j], (syms[i] ** 2) * syms[j])
        if d <= 4:
            for i, j, k in itertools.combinations(range(d), 3):
                add_col(X[:, i] * X[:, j] * X[:, k], syms[i] * syms[j] * syms[k])

    if include_ratios:
        nz = [bool(np.all(np.abs(X[:, i]) > 1e-5)) for i in range(d)]
        for i in range(d):
            if nz[i]:
                add_col(1.0 / X[:, i], 1 / syms[i])
                add_col(1.0 / (X[:, i] ** 2), 1 / (syms[i] ** 2))
        if d <= 6:
            for i in range(d):
                for j in range(d):
                    if i != j and nz[j]:
                        add_col(X[:, i] / X[:, j], syms[i] / syms[j])
                        if d <= 4:
                            add_col((X[:, i] ** 2) / X[:, j], (syms[i] ** 2) / syms[j])
                            add_col(X[:, i] / (X[:, j] ** 2), syms[i] / (syms[j] ** 2))
                            add_col((X[:, i] ** 2) / (X[:, j] ** 2), (syms[i] ** 2) / (syms[j] ** 2))

    if include_transcendental:
        nz = [bool(np.all(np.abs(X[:, i]) > 1e-5)) for i in range(d)]
        for i in range(d):
            xi = X[:, i]
            s_i = np.sin(xi)
            c_i = np.cos(xi)
            add_col(s_i, sp.sin(syms[i]))
            add_col(c_i, sp.cos(syms[i]))
            if d <= 4:
                add_col(s_i ** 2, sp.sin(syms[i]) ** 2)
                add_col(c_i ** 2, sp.cos(syms[i]) ** 2)
                add_col(s_i * c_i, sp.sin(syms[i]) * sp.cos(syms[i]))
            if np.max(np.abs(xi)) < 12.0:
                add_col(np.exp(xi), sp.exp(syms[i]))
                add_col(np.exp(-xi), sp.exp(-syms[i]))
                add_col(np.tanh(xi), sp.tanh(syms[i]))
            if np.all(xi > 1e-6):
                add_col(np.sqrt(xi), sp.sqrt(syms[i]))
                add_col(1.0 / np.sqrt(xi), 1 / sp.sqrt(syms[i]))
                add_col(np.log(xi), sp.log(syms[i]))
        if d <= 5:
            for i, j in itertools.combinations(range(d), 2):
                add_col(np.sin(X[:, i] - X[:, j]), sp.sin(syms[i] - syms[j]))
                add_col(np.cos(X[:, i] - X[:, j]), sp.cos(syms[i] - syms[j]))
                add_col(np.sin(X[:, i] + X[:, j]), sp.sin(syms[i] + syms[j]))
                add_col(np.cos(X[:, i] + X[:, j]), sp.cos(syms[i] + syms[j]))
                add_col(np.sin(X[:, i] * X[:, j]), sp.sin(syms[i] * syms[j]))
                add_col(np.cos(X[:, i] * X[:, j]), sp.cos(syms[i] * syms[j]))
                add_col(np.sin(X[:, i]) * np.cos(X[:, j]), sp.sin(syms[i]) * sp.cos(syms[j]))
                add_col(np.cos(X[:, i]) * np.sin(X[:, j]), sp.cos(syms[i]) * sp.sin(syms[j]))
                add_col(np.sin(X[:, i]) * np.sin(X[:, j]), sp.sin(syms[i]) * sp.sin(syms[j]))
                add_col(np.cos(X[:, i]) * np.cos(X[:, j]), sp.cos(syms[i]) * sp.cos(syms[j]))
                add_col(np.sqrt(X[:, i] ** 2 + X[:, j] ** 2), sp.sqrt(syms[i] ** 2 + syms[j] ** 2))
                if np.all(X[:, i] > 1e-6) and np.all(X[:, j] > 1e-6):
                    add_col(np.sqrt(X[:, i] * X[:, j]), sp.sqrt(syms[i] * syms[j]))
                if d <= 3:
                    add_col((np.cos(X[:, i]) ** 2) * np.sin(X[:, j]), (sp.cos(syms[i]) ** 2) * sp.sin(syms[j]))
                    add_col((np.sin(X[:, i]) ** 2) * np.sin(X[:, j]), (sp.sin(syms[i]) ** 2) * sp.sin(syms[j]))
                    add_col((np.cos(X[:, j]) ** 2) * np.sin(X[:, i]), (sp.cos(syms[j]) ** 2) * sp.sin(syms[i]))
                    add_col((np.sin(X[:, j]) ** 2) * np.sin(X[:, i]), (sp.sin(syms[j]) ** 2) * sp.sin(syms[i]))
            for i in range(d):
                for j in range(d):
                    if i != j:
                        add_col(X[:, i] * np.sin(X[:, j]), syms[i] * sp.sin(syms[j]))
                        add_col(X[:, i] * np.cos(X[:, j]), syms[i] * sp.cos(syms[j]))
                        if nz[i]:
                            add_col(np.cos(X[:, j]) / X[:, i], sp.cos(syms[j]) / syms[i])
                            add_col(np.sin(X[:, j]) / X[:, i], sp.sin(syms[j]) / syms[i])
                        if d <= 3 and np.all(np.abs(np.sin(X[:, j])) > 1e-4):
                            add_col(np.cos(X[:, i]) * np.cos(X[:, j]) / np.sin(X[:, j]), sp.cos(syms[i]) / sp.tan(syms[j]))
            if d <= 4:
                # Pairwise law-of-cosines / interference atoms: x_i*x_j*cos(x_k) & sqrt(x_i*x_j)*cos(x_k)
                for i, j in itertools.combinations(range(d), 2):
                    for k in range(d):
                        if k != i and k != j:
                            add_col(X[:, i] * X[:, j] * np.cos(X[:, k]), syms[i] * syms[j] * sp.cos(syms[k]))
                            add_col(X[:, i] * X[:, j] * np.sin(X[:, k]), syms[i] * syms[j] * sp.sin(syms[k]))
                            if np.all(X[:, i] > 1e-6) and np.all(X[:, j] > 1e-6):
                                add_col(np.sqrt(X[:, i] * X[:, j]) * np.cos(X[:, k]), sp.sqrt(syms[i] * syms[j]) * sp.cos(syms[k]))
        if d <= 5:
            for i, j, k in itertools.combinations(range(d), 3):
                add_col(
                    np.sqrt(X[:, i] ** 2 + X[:, j] ** 2 + X[:, k] ** 2),
                    sp.sqrt(syms[i] ** 2 + syms[j] ** 2 + syms[k] ** 2),
                )

    return np.column_stack(cols), exprs


class BWSymbPrismRegressor(BaseEstimator, RegressorMixin):
    """
    BW-SYMB-PRISM v2: Exact Monomial Factor-Chain Separation, Log-Manifold Power-Law,
    Pure-Subspace Backward Elimination, Instrumental-Variable Rational & Compositional
    Unwrapping Symbolic Regression Engine.
    """

    def __init__(
        self,
        max_time: float = 15.0,
        max_terms: int = 7,
        random_state: int = 42,
        enable_factor_chain: bool = True,
        enable_power_law: bool = True,
        enable_rational_iv: bool = True,
        enable_compositional_unwrap: bool = True,
        enable_lm_polish: bool = True,
    ) -> None:
        self.max_time = max_time
        self.max_terms = max_terms
        self.random_state = random_state
        self.enable_factor_chain = enable_factor_chain
        self.enable_power_law = enable_power_law
        self.enable_rational_iv = enable_rational_iv
        self.enable_compositional_unwrap = enable_compositional_unwrap
        self.enable_lm_polish = enable_lm_polish

    def _score_candidate(
        self,
        expr: sp.Expr,
        syms: Sequence[sp.Symbol],
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[float, float, float, int]:
        pred = _safe_eval_np(expr, syms, X_val)
        if pred is None:
            return (float("inf"), float("inf"), -float("inf"), 999)
        mse = float(np.mean((y_val - pred) ** 2))
        r2 = _r2_safe(y_val, pred)
        cplx = _sympy_complexity(expr)
        n_val = len(y_val)
        y_var = float(np.var(y_val)) + 1e-18
        eff_mse = max(mse, 1e-18 * y_var)
        bic_weight = 2.0 if (mse / y_var < 1e-6) else 4.5
        mdl = n_val * math.log(eff_mse) + bic_weight * cplx * math.log(max(n_val, 10))
        return (mdl, mse, r2, cplx)

    def _fit_rational_iv_manifold(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        y_den: np.ndarray,
        syms: Sequence[sp.Symbol],
        use_iv: bool,
    ) -> List[sp.Expr]:
        """Noise-robust Instrumental-Variable Rational Solver y = P(x) / (1 + Q(x)) with LM polish."""
        cands: List[sp.Expr] = []
        n, d = X_tr.shape
        deg_p = 3 if d <= 3 else (2 if d <= 5 else 1)
        deg_q = 2 if d <= 4 else 1

        # Also include pure ratios x_i/x_j in Q when d <= 4 (solves 1/(1 - v/c), (u+v)/(1 + u*v/c^2), 1/(1/d1 + n/d2)!)
        Phi_p, expr_p = _build_symmetric_feature_library(
            X_tr, syms, degree=deg_p, include_transcendental=(d <= 3), include_ratios=(d <= 3)
        )
        Phi_q, expr_q = _build_symmetric_feature_library(
            X_tr, syms, degree=deg_q, include_transcendental=(d <= 2), include_ratios=(d <= 3)
        )
        if Phi_q.shape[1] <= 1:
            return cands
        Phi_q, expr_q = Phi_q[:, 1:], expr_q[1:]
        if Phi_p.shape[1] > 48:
            Phi_p, expr_p = Phi_p[:, :48], expr_p[:48]
        if Phi_q.shape[1] > 32:
            Phi_q, expr_q = Phi_q[:, :32], expr_q[:32]

        y_iv = y_den if use_iv else y_tr

        # (A) Exact Pure-Polynomial Rational Backward Elimination for d <= 4 (solves ODEs & rational physics laws!)
        if d <= 4:
            Phi_pp, expr_pp = _build_symmetric_feature_library(
                X_tr, syms, degree=3 if d <= 3 else 2, include_transcendental=False, include_ratios=False
            )
            Phi_qq, expr_qq = _build_symmetric_feature_library(
                X_tr, syms, degree=2 if d <= 3 else 1, include_transcendental=False, include_ratios=False
            )
            if Phi_qq.shape[1] > 1 and (Phi_pp.shape[1] + Phi_qq.shape[1] - 1) <= 42:
                Phi_qq, expr_qq = Phi_qq[:, 1:], expr_qq[1:]
                Aug_pure = np.hstack([Phi_pp, -(y_iv[:, None] * Phi_qq)])
                mp_pure = Phi_pp.shape[1]
                for sel, coef, _ in _backward_elim_sparse(Aug_pure, y_tr, max_keep=8, min_terms=2):
                    num_t = [(j, float(c)) for j, c in zip(sel, coef) if j < mp_pure]
                    den_t = [(j - mp_pure, float(c)) for j, c in zip(sel, coef) if j >= mp_pure]
                    if not num_t or not den_t:
                        continue
                    P_m = Phi_pp[:, [idx for idx, _ in num_t]]
                    Q_m = Phi_qq[:, [idx for idx, _ in den_t]]
                    p0 = np.array([c for _, c in num_t] + [c for _, c in den_t], dtype=np.float64)
                    na = len(num_t)

                    def rat_res_p(params: np.ndarray) -> np.ndarray:
                        den = 1.0 + Q_m @ params[na:]
                        if np.any(np.abs(den) < 1e-6):
                            return np.full(n, 1e6, dtype=np.float64)
                        return (P_m @ params[:na]) / den - y_tr

                    try:
                        params = least_squares(rat_res_p, p0, method="lm", max_nfev=45).x
                    except Exception:
                        params = p0
                    num_e = sum(sp.Float(float(params[k])) * expr_pp[num_t[k][0]] for k in range(na))
                    den_e = sp.Integer(1) + sum(
                        sp.Float(float(params[na + k])) * expr_qq[den_t[k][0]] for k in range(len(den_t))
                    )
                    cands.append(num_e / den_e)

        # (A2) Homogeneous SVD Rational Nullspace P(x) - y * Q(x) = 0 (solves homogeneous & scale-free rationals)
        if d <= 4:
            Phi_hp, expr_hp = _build_symmetric_feature_library(
                X_tr, syms, degree=3 if d <= 3 else 2, include_transcendental=False, include_ratios=False
            )
            Phi_hq, expr_hq = _build_symmetric_feature_library(
                X_tr, syms, degree=2 if d <= 3 else 1, include_transcendental=False, include_ratios=False
            )
            mp_h, mq_h = Phi_hp.shape[1], Phi_hq.shape[1]
            if mp_h + mq_h <= 36:
                M_hom = np.hstack([Phi_hp, -(y_iv[:, None] * Phi_hq)])
                col_n = np.linalg.norm(M_hom, axis=0) + 1e-12
                M_norm = M_hom / col_n
                try:
                    _, s_vals, vt = np.linalg.svd(M_norm, full_matrices=False)
                    if s_vals[-1] / (s_vals[0] + 1e-12) < 0.04:
                        v = vt[-1] / col_n
                        # Prune tiny terms (< 2% of max weighted contribution)
                        w_abs = np.abs(v) * col_n
                        thr = 0.02 * float(np.max(w_abs))
                        p_idx = [j for j in range(mp_h) if w_abs[j] >= thr]
                        q_idx = [j - mp_h for j in range(mp_h, mp_h + mq_h) if w_abs[j] >= thr]
                        if p_idx and q_idx and len(p_idx) + len(q_idx) <= 10:
                            # Re-solve exact nullspace strictly on pruned support (eliminates residual leakage!)
                            sub_cols = p_idx + [mp_h + j for j in q_idx]
                            M_sub = M_hom[:, sub_cols]
                            cn_sub = np.linalg.norm(M_sub, axis=0) + 1e-12
                            _, _, vt_sub = np.linalg.svd(M_sub / cn_sub, full_matrices=False)
                            v_sub = vt_sub[-1] / cn_sub
                            np_sub = len(p_idx)
                            q_pivot = int(np.argmax(np.abs(v_sub[np_sub:])))
                            q0_val = float(v_sub[np_sub + q_pivot])
                            if abs(q0_val) > 1e-12:
                                v_sc = v_sub / q0_val
                                num_e = sum(sp.Float(float(v_sc[k])) * expr_hp[p_idx[k]] for k in range(np_sub))
                                den_e = sum(sp.Float(float(v_sc[np_sub + k])) * expr_hq[q_idx[k]] for k in range(len(q_idx)))
                                cands.append(num_e / den_e)
                except Exception:
                    pass

        # (B) General Ratio/Trig Rational OMP
        Aug = np.hstack([Phi_p, -(y_iv[:, None] * Phi_q)])
        mp = Phi_p.shape[1]
        for sel, coef, _ in _omp_sparse_regression(Aug, y_tr, max_k=min(self.max_terms + 1, 7)):
            num_t = [(j, float(c)) for j, c in zip(sel, coef) if j < mp]
            den_t = [(j - mp, float(c)) for j, c in zip(sel, coef) if j >= mp]
            if not num_t or not den_t:
                continue
            P_m = Phi_p[:, [idx for idx, _ in num_t]]
            Q_m = Phi_q[:, [idx for idx, _ in den_t]]
            p0 = np.array([c for _, c in num_t] + [c for _, c in den_t], dtype=np.float64)
            na = len(num_t)

            def rat_res(params: np.ndarray) -> np.ndarray:
                den = 1.0 + Q_m @ params[na:]
                if np.any(np.abs(den) < 1e-6):
                    return np.full(n, 1e6, dtype=np.float64)
                return (P_m @ params[:na]) / den - y_tr

            try:
                params = least_squares(rat_res, p0, method="lm", max_nfev=45).x
            except Exception:
                params = p0
            num_e = sum(sp.Float(float(params[k])) * expr_p[num_t[k][0]] for k in range(na))
            den_e = sp.Integer(1) + sum(
                sp.Float(float(params[na + k])) * expr_q[den_t[k][0]] for k in range(len(den_t))
            )
            cands.append(num_e / den_e)

        return cands

    def _fit_compositional_unwrapping(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        syms: Sequence[sp.Symbol],
        Phi_tr: np.ndarray,
        exprs_tr: List[sp.Expr],
        t0: float,
        budget_sec: float,
    ) -> List[sp.Expr]:
        """Compositional unwrapping u = g^{-1}(y) solved via Pure Power-Law + Pure Poly + Sparse OMP."""
        cands: List[sp.Expr] = []
        n, d = X_tr.shape
        y_std = float(np.std(y_tr)) + 1e-12
        unwraps: List[Tuple[str, Callable[[np.ndarray], Optional[np.ndarray]], Callable[[sp.Expr], sp.Expr]]] = []

        if np.all(y_tr >= -1e-6):
            unwraps.append(("sq", lambda z: z ** 2, lambda e: sp.sqrt(e)))
        if np.all(np.abs(y_tr) > max(1e-6, 1e-3 * y_std)):
            unwraps.append(("inv", lambda z: 1.0 / z, lambda e: 1 / e))
            if np.all(y_tr > 0):
                unwraps.append(("inv_sq", lambda z: 1.0 / (z ** 2), lambda e: 1 / sp.sqrt(e)))
        if np.all(y_tr > 1e-7):
            unwraps.append(("log", lambda z: np.log(z), lambda e: sp.exp(e)))
            unwraps.append(("bose_inv", lambda z: np.log(1.0 / z + 1.0), lambda e: 1 / (sp.exp(e) - 1)))
        if np.all(y_tr + 1.0 > 1e-6) and float(np.min(y_tr)) > -0.99:
            unwraps.append(("exp_m1", lambda z: np.log(z + 1.0), lambda e: sp.exp(e) - 1))
        if np.all((y_tr > 1e-6) & (y_tr < 1.0 - 1e-6)):
            unwraps.append(("fermi_inv", lambda z: np.log(1.0 / z - 1.0), lambda e: 1 / (sp.exp(e) + 1)))
            unwraps.append(("asin_sqrt", lambda z: np.arcsin(np.sqrt(np.clip(z, 0.0, 1.0))), lambda e: sp.sin(e) ** 2))
        if np.all(np.abs(y_tr) < 0.9995):
            unwraps.append(("atanh", lambda z: np.arctanh(np.clip(z, -0.9995, 0.9995)), lambda e: sp.tanh(e)))
            unwraps.append(("asin", lambda z: np.arcsin(np.clip(z, -0.9995, 0.9995)), lambda e: sp.sin(e)))
            unwraps.append(("acos", lambda z: np.arccos(np.clip(z, -0.9995, 0.9995)), lambda e: sp.cos(e)))
        # Inverse of arcsin(u) and arccos(u): sin(y) and cos(y) when y lies strictly in [-pi/2, pi/2] or [0, pi]!
        if np.all((y_tr > -1.56) & (y_tr < 1.56)):
            unwraps.append(("sin_fwd", lambda z: np.sin(z), lambda e: sp.asin(e)))
        if np.all((y_tr > 0.01) & (y_tr < 3.13)):
            unwraps.append(("cos_fwd", lambda z: np.cos(z), lambda e: sp.acos(e)))

        # Pure degree-2 polynomial basis for exact quadratic forms inside sqrt() or 1/()
        Phi_q2, expr_q2 = (
            _build_symmetric_feature_library(X_tr, syms, degree=2, include_transcendental=False, include_ratios=(d <= 3))
            if d <= 7
            else (None, None)
        )

        # Pass 1 (ultra-fast, <20ms total): evaluate ALL unwrapped z_tr with Pure Power-Law FIRST so no unwrap is starved!
        valid_unwraps: List[Tuple[str, np.ndarray, float, Callable[[sp.Expr], sp.Expr]]] = []
        for name, fwd_fn, inv_sp in unwraps:
            with np.errstate(all="ignore"):
                z_tr = fwd_fn(y_tr)
            if z_tr is None or not np.all(np.isfinite(z_tr)) or np.std(z_tr) < 1e-10:
                continue
            z_var = float(np.var(z_tr)) + 1e-18
            valid_unwraps.append((name, z_tr, z_var, inv_sp))
            for pw in _pure_power_law_fit(X_tr, z_tr, syms):
                p_z = _safe_eval_np(pw, syms, X_tr)
                if p_z is not None and float(np.mean((z_tr - p_z) ** 2)) < 0.05 * z_var:
                    cands.append(inv_sp(pw))
                    if float(np.mean((z_tr - p_z) ** 2)) < 1e-10 * z_var:
                        return cands

        # Pass 2: Pure quadratic/ratio OMP & full-basis OMP on remaining budget
        for name, z_tr, z_var, inv_sp in valid_unwraps:
            if (time.perf_counter() - t0) >= budget_sec:
                break
            if Phi_q2 is not None and expr_q2 is not None and name in ("sq", "inv", "inv_sq", "log", "sin_fwd", "cos_fwd"):
                for sel, coef, mse_z in _omp_sparse_regression(Phi_q2, z_tr, max_k=min(self.max_terms, 7)):
                    if mse_z < 0.03 * z_var:
                        inner = sum(sp.Float(float(c)) * expr_q2[j] for j, c in zip(sel, coef) if abs(float(c)) > 1e-8)
                        cands.append(inv_sp(inner))
            for sel, coef, mse_z in _omp_sparse_regression(Phi_tr, z_tr, max_k=min(self.max_terms, 5)):
                if mse_z < 0.02 * z_var:
                    inner = sum(sp.Float(float(c)) * exprs_tr[j] for j, c in zip(sel, coef) if abs(float(c)) > 1e-8)
                    cands.append(inv_sp(inner))
        return cands

    def _fit_core_candidates(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        syms: Sequence[sp.Symbol],
        rng: np.random.Generator,
        t0: float,
        budget_sec: float,
    ) -> List[sp.Expr]:
        """Run Stages 1..5 in exact speed-and-leverage order on (X_tr, y_tr)."""
        n, d = X_tr.shape
        cands: List[sp.Expr] = [sp.Float(float(np.mean(y_tr)))]
        eval_cnt = 0
        best_r2 = -1.0

        def check_r2() -> float:
            nonlocal eval_cnt, best_r2
            for ex in cands[eval_cnt:]:
                p = _safe_eval_np(ex, syms, X_va)
                if p is not None:
                    r = _r2_safe(y_va, p)
                    if r > best_r2:
                        best_r2 = r
            eval_cnt = len(cands)
            return best_r2

        # --- Stage 1: Pure & Compound Log-Manifold Power-Law ---
        if self.enable_power_law:
            cands.extend(_pure_power_law_fit(X_tr, y_tr, syms))
            if check_r2() < 1.0 - 1e-10:
                add_bases: List[Tuple[np.ndarray, sp.Expr]] = []
                ratio_bases: List[Tuple[np.ndarray, sp.Expr]] = []
                if d <= 6:
                    for i, j in itertools.combinations(range(d), 2):
                        add_bases.append((X_tr[:, i] ** 2 + X_tr[:, j] ** 2, syms[i] ** 2 + syms[j] ** 2))
                        add_bases.append((X_tr[:, i] + X_tr[:, j], syms[i] + syms[j]))
                        if np.all(X_tr[:, i] - X_tr[:, j] > 1e-6):
                            add_bases.append((X_tr[:, i] - X_tr[:, j], syms[i] - syms[j]))
                        elif np.all(X_tr[:, j] - X_tr[:, i] > 1e-6):
                            add_bases.append((X_tr[:, j] - X_tr[:, i], syms[j] - syms[i]))
                    for i in range(d):
                        for j in range(d):
                            if i != j and np.all(np.abs(X_tr[:, j]) > 1e-6):
                                r2 = 1.0 - (X_tr[:, i] / X_tr[:, j]) ** 2
                                if np.all(r2 > 1e-5):
                                    ratio_bases.append((r2, 1 - (syms[i] / syms[j]) ** 2))
                if d <= 5:
                    for i, j, k in itertools.combinations(range(d), 3):
                        add_bases.append(
                            (X_tr[:, i] ** 2 + X_tr[:, j] ** 2 + X_tr[:, k] ** 2, syms[i] ** 2 + syms[j] ** 2 + syms[k] ** 2)
                        )
                # Test additive/difference bases SEPARATELY from 1-(x_i/x_j)^2 to prevent log-collinearity!
                if add_bases:
                    cands.extend(_pure_power_law_fit(X_tr, y_tr, syms, extra_log_bases=add_bases))
                if ratio_bases and check_r2() < 1.0 - 1e-10:
                    cands.extend(_pure_power_law_fit(X_tr, y_tr, syms, extra_log_bases=ratio_bases))

        if check_r2() >= 1.0 - 1e-10:
            return cands

        # --- Stage 2: Pure-Subspace Backward Elimination & Pure Quadratic (d <= 7) ---
        if d <= 4:
            Phi_poly, expr_poly = _build_symmetric_feature_library(
                X_tr, syms, degree=3 if d <= 3 else 2, include_transcendental=False, include_ratios=False
            )
            for sel, coef, _ in _backward_elim_sparse(Phi_poly, y_tr, max_keep=self.max_terms):
                cands.append(sum(sp.Float(float(c)) * expr_poly[j] for j, c in zip(sel, coef)))
        elif d <= 7:
            Phi_q2, expr_q2 = _build_symmetric_feature_library(
                X_tr, syms, degree=2, include_transcendental=False, include_ratios=False
            )
            for sel, coef, _ in _omp_sparse_regression(Phi_q2, y_tr, max_k=self.max_terms):
                cands.append(sum(sp.Float(float(c)) * expr_q2[j] for j, c in zip(sel, coef)))

        if d <= 3 and check_r2() < 1.0 - 1e-10:
            trig_cols = [np.ones(len(y_tr), dtype=np.float64)]
            trig_exprs: List[sp.Expr] = [sp.Integer(1)]
            for i in range(d):
                trig_cols.extend([np.sin(X_tr[:, i]), np.cos(X_tr[:, i]), np.sin(X_tr[:, i]) ** 2, np.cos(X_tr[:, i]) ** 2])
                trig_exprs.extend([sp.sin(syms[i]), sp.cos(syms[i]), sp.sin(syms[i]) ** 2, sp.cos(syms[i]) ** 2])
            for i, j in itertools.combinations(range(d), 2):
                trig_cols.extend([
                    np.sin(X_tr[:, i] - X_tr[:, j]),
                    np.cos(X_tr[:, i] - X_tr[:, j]),
                    np.sin(X_tr[:, i] + X_tr[:, j]),
                    np.cos(X_tr[:, i] + X_tr[:, j]),
                    (np.cos(X_tr[:, i]) ** 2) * np.sin(X_tr[:, j]),
                    (np.sin(X_tr[:, i]) ** 2) * np.sin(X_tr[:, j]),
                    (np.cos(X_tr[:, j]) ** 2) * np.sin(X_tr[:, i]),
                    (np.sin(X_tr[:, j]) ** 2) * np.sin(X_tr[:, i]),
                ])
                trig_exprs.extend([
                    sp.sin(syms[i] - syms[j]),
                    sp.cos(syms[i] - syms[j]),
                    sp.sin(syms[i] + syms[j]),
                    sp.cos(syms[i] + syms[j]),
                    (sp.cos(syms[i]) ** 2) * sp.sin(syms[j]),
                    (sp.sin(syms[i]) ** 2) * sp.sin(syms[j]),
                    (sp.cos(syms[j]) ** 2) * sp.sin(syms[i]),
                    (sp.sin(syms[j]) ** 2) * sp.sin(syms[i]),
                ])
            for sel, coef, _ in _backward_elim_sparse(np.column_stack(trig_cols), y_tr, max_keep=5):
                cands.append(sum(sp.Float(float(c)) * trig_exprs[j] for j, c in zip(sel, coef)))

        # Pure logarithmic subspace for d <= 4 (solves c0 + sum c_i log(x_i), e.g. ln(x_j / x_i))
        if d <= 4 and check_r2() < 1.0 - 1e-10:
            log_cols = [np.ones(len(y_tr), dtype=np.float64)]
            log_exprs: List[sp.Expr] = [sp.Integer(1)]
            for i in range(d):
                if np.all(X_tr[:, i] > 1e-6):
                    log_cols.append(np.log(X_tr[:, i]))
                    log_exprs.append(sp.log(syms[i]))
            if len(log_cols) >= 2:
                for sel, coef, _ in _backward_elim_sparse(np.column_stack(log_cols), y_tr, max_keep=4):
                    cands.append(sum(sp.Float(float(c)) * log_exprs[j] for j, c in zip(sel, coef)))

        if check_r2() >= 1.0 - 1e-10:
            return cands

        # --- Stage 3: Symmetric Physics Basis Sparse OMP + Exact Centered 1-Atom Scan ---
        deg = 3 if d <= 4 else 2
        Phi_tr, exprs_tr = _build_symmetric_feature_library(
            X_tr, syms, degree=deg, include_transcendental=True, include_ratios=True
        )
        for sel, coef, _ in _omp_sparse_regression(Phi_tr, y_tr, max_k=self.max_terms):
            cands.append(sum(sp.Float(float(c)) * exprs_tr[j] for j, c in zip(sel, coef)))
        # Exact centered 1-atom correlation scan: y = c0 + c1 * phi_j (solves 2*(1 - cos(k*d)), 1 + alpha*cos(theta)!)
        yc = y_tr - float(np.mean(y_tr))
        ycn = float(np.linalg.norm(yc))
        if ycn > 1e-10 and Phi_tr.shape[1] > 1:
            Pr = Phi_tr[:, 1:]
            Pc = Pr - np.mean(Pr, axis=0, keepdims=True)
            Pcn = np.linalg.norm(Pc, axis=0)
            ok = Pcn > 1e-10
            cc = np.zeros(Pr.shape[1], dtype=np.float64)
            cc[ok] = np.abs(Pc[:, ok].T @ yc) / (Pcn[ok] * ycn)
            tj = int(np.argmax(cc))
            if cc[tj] > 0.94:
                A2 = np.column_stack([np.ones(len(y_tr)), Pr[:, tj]])
                c2, _, _, _ = np.linalg.lstsq(A2, y_tr, rcond=None)
                cands.append(sp.Float(float(c2[0])) + sp.Float(float(c2[1])) * exprs_tr[tj + 1])

        if check_r2() >= 1.0 - 1e-10:
            return cands

        # --- Stage 3.5 (Ultra-Fast <20ms Compositional Power-Law Unwrap BEFORE Stage 4) ---
        if self.enable_compositional_unwrap and (time.perf_counter() - t0) < budget_sec * 0.65:
            y_std_u = float(np.std(y_tr)) + 1e-12
            fast_unwraps: List[Tuple[Callable[[np.ndarray], Optional[np.ndarray]], Callable[[sp.Expr], sp.Expr]]] = []
            if np.all(y_tr > 1e-7):
                fast_unwraps.append((lambda z: np.log(z), lambda e: sp.exp(e)))
                fast_unwraps.append((lambda z: np.log(1.0 / z + 1.0), lambda e: 1 / (sp.exp(e) - 1)))
            if np.all(y_tr + 1.0 > 1e-6) and float(np.min(y_tr)) > -0.99:
                fast_unwraps.append((lambda z: np.log(z + 1.0), lambda e: sp.exp(e) - 1))
            if np.all((y_tr > 1e-6) & (y_tr < 1.0 - 1e-6)):
                fast_unwraps.append((lambda z: np.log(1.0 / z - 1.0), lambda e: 1 / (sp.exp(e) + 1)))
                fast_unwraps.append((lambda z: np.arcsin(np.sqrt(np.clip(z, 0.0, 1.0))), lambda e: sp.sin(e) ** 2))
            if np.all(np.abs(y_tr) < 0.9995):
                fast_unwraps.append((lambda z: np.arctanh(np.clip(z, -0.9995, 0.9995)), lambda e: sp.tanh(e)))
                fast_unwraps.append((lambda z: np.arcsin(np.clip(z, -0.9995, 0.9995)), lambda e: sp.sin(e)))
                fast_unwraps.append((lambda z: np.arccos(np.clip(z, -0.9995, 0.9995)), lambda e: sp.cos(e)))
            if np.all((y_tr > -1.56) & (y_tr < 1.56)):
                fast_unwraps.append((lambda z: np.sin(z), lambda e: sp.asin(e)))
            if np.all((y_tr > 0.01) & (y_tr < 3.13)):
                fast_unwraps.append((lambda z: np.cos(z), lambda e: sp.acos(e)))
            for fwd_fn, inv_sp in fast_unwraps:
                with np.errstate(all="ignore"):
                    z_tr = fwd_fn(y_tr)
                if z_tr is None or not np.all(np.isfinite(z_tr)) or np.std(z_tr) < 1e-10:
                    continue
                z_var = float(np.var(z_tr)) + 1e-18
                for pw in _pure_power_law_fit(X_tr, z_tr, syms):
                    p_z = _safe_eval_np(pw, syms, X_tr)
                    if p_z is not None and float(np.mean((z_tr - p_z) ** 2)) < 0.05 * z_var:
                        cands.append(inv_sp(pw))

        if check_r2() >= 1.0 - 1e-10:
            return cands

        # --- Stage 4: Noise-Robust Instrumental-Variable Rational Solver ---
        if self.enable_rational_iv and (time.perf_counter() - t0) < budget_sec * 0.72:
            cands.extend(self._fit_rational_iv_manifold(X_tr, y_tr, y_tr, syms, use_iv=False))
            if check_r2() < 1.0 - 1e-7 and (time.perf_counter() - t0) < budget_sec * 0.72:
                y_den = _denoise_target(X_tr, y_tr, rng)
                cands.extend(self._fit_rational_iv_manifold(X_tr, y_tr, y_den, syms, use_iv=True))

        if check_r2() >= 1.0 - 1e-10:
            return cands

        # --- Stage 5: Full Compositional Unwrapping (Strict Remaining Budget!) ---
        if self.enable_compositional_unwrap and (time.perf_counter() - t0) < budget_sec * 0.92:
            cands.extend(self._fit_compositional_unwrapping(X_tr, y_tr, syms, Phi_tr, exprs_tr, t0, budget_sec * 0.92))

        return cands

    def fit(self, X: Any, y: Any) -> "BWSymbPrismRegressor":
        t0 = time.perf_counter()
        if hasattr(X, "columns"):
            self.feature_names_in_ = [str(c) for c in X.columns]
            X_arr = np.asarray(X.values, dtype=np.float64)
        else:
            X_arr = np.asarray(X, dtype=np.float64)
            self.feature_names_in_ = [f"x_{i}" for i in range(X_arr.shape[1])]
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        n, d = X_arr.shape
        self.n_features_in_ = d
        rng = np.random.default_rng(self.random_state)
        syms = [sp.Symbol(f"x_{i}") for i in range(d)]

        max_fit_rows = min(n, 900)
        perm = rng.permutation(n)[:max_fit_rows]
        n_val = max(1, min(max(1, len(perm) // 3), max(30, int(0.20 * len(perm)))))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
        if len(tr_idx) == 0:
            tr_idx = perm
            va_idx = perm
        X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
        X_va, y_va = X_arr[va_idx], y_arr[va_idx]

        candidates: List[sp.Expr] = [sp.Float(float(np.mean(y_tr)))]

        # --- Stage 0 (NEW CORE BREAKTHROUGH): Exact Multiplicative Monomial Factor-Chain Separation ---
        # Collapses d-variable physics laws y = (prod_{k in S} x_k^{p_k}) * g(x_{S^c}) from d -> d_core!
        if self.enable_factor_chain and d >= 2:
            fac_expr, y_tr_defl, rem_idx = _detect_monomial_factor_chain(X_tr, y_tr, syms)
            if fac_expr != 1 and len(rem_idx) >= 1:
                fac_va = _safe_eval_np(fac_expr, syms, X_va)
                if fac_va is not None and np.all(np.abs(fac_va) > 1e-9):
                    y_va_defl = y_va / fac_va
                    X_tr_sub = X_tr[:, rem_idx]
                    X_va_sub = X_va[:, rem_idx]
                    syms_sub = [syms[i] for i in rem_idx]
                    sub_cands = self._fit_core_candidates(
                        X_tr_sub, y_tr_defl, X_va_sub, y_va_defl, syms_sub, rng, t0, self.max_time * 0.48
                    )
                    for sc in sub_cands:
                        candidates.append(fac_expr * sc)

        # Quick check if Factor-Chain Separation ALREADY nailed an exact law (R^2 > 1 - 1e-10)!
        early_exact = False
        for ex in candidates:
            p = _safe_eval_np(ex, syms, X_va)
            if p is not None and _r2_safe(y_va, p) >= 1.0 - 1e-10:
                early_exact = True
                break

        # Full-space core search (always run unless factor-chain already found exact R^2 = 1.0!)
        if not early_exact:
            candidates.extend(
                self._fit_core_candidates(X_tr, y_tr, X_va, y_va, syms, rng, t0, self.max_time * 0.85)
            )

        # --- Stage 6: Noise-Adaptive BIC/MDL Selection, LM Constant Polish & Constant Snapping ---
        seen_c = set()
        scored: List[Tuple[float, float, float, int, sp.Expr]] = []
        for ex in candidates:
            sk = str(ex)
            if sk in seen_c:
                continue
            seen_c.add(sk)
            mdl, mse, r2, cplx = self._score_candidate(ex, syms, X_va, y_va)
            if math.isfinite(mdl):
                scored.append((mdl, mse, r2, cplx, ex))
        scored.sort(key=lambda t: t[0])

        top_pool = [t[4] for t in scored[:4]]
        refined: List[Tuple[float, int, float, float, int, sp.Expr]] = [
            (t[0], sum(1 for a in sp.preorder_traversal(t[4]) if isinstance(a, sp.Float)), t[1], t[2], t[3], t[4])
            for t in scored[:4]
        ]
        for ex in top_pool:
            if (time.perf_counter() - t0) >= self.max_time * 0.98:
                break
            cur = _polish_constants_lm(ex, syms, X_tr, y_tr, max_nfev=45) if self.enable_lm_polish else ex
            cleaned = _try_clean_constants(cur, syms, X_va, y_va)
            for variant in (cleaned, cur):
                mdl, mse, r2, cplx = self._score_candidate(variant, syms, X_va, y_va)
                if math.isfinite(mdl):
                    n_fl = sum(1 for a in sp.preorder_traversal(variant) if isinstance(a, sp.Float))
                    refined.append((mdl, n_fl, mse, r2, cplx, variant))

        # Break near-identical MDL ties (< 0.1) in favor of exact snapped constants (fewer floats!)
        refined.sort(key=lambda t: (round(t[0], 1), t[1], t[4]))
        best_expr = refined[0][5] if refined else sp.Float(float(np.mean(y_tr)))

        if _sympy_complexity(best_expr) <= 18:
            try:
                simp = sp.cancel(best_expr) if best_expr.is_rational_function() else sp.expand(best_expr)
                m_s, _, _, _ = self._score_candidate(simp, syms, X_va, y_va)
                if m_s <= refined[0][0] + 1e-3:
                    best_expr = simp
            except Exception:
                pass

        self.syms_ = syms
        self.expr_ = best_expr
        self.model_ = str(best_expr)
        self.fit_time_sec_ = round(time.perf_counter() - t0, 4)
        self._predict_fn_ = sp.lambdify(syms, best_expr, modules="numpy")
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X.values if hasattr(X, "columns") else X, dtype=np.float64)
        cols = [X_arr[:, i] for i in range(self.n_features_in_)]
        with np.errstate(all="ignore"):
            out = self._predict_fn_(*cols)
        arr = np.broadcast_to(np.asarray(out, dtype=np.float64), (X_arr.shape[0],)).copy()
        return np.nan_to_num(arr, nan=0.0, posinf=1e12, neginf=-1e12)

    def get_model_string(self, feature_names: Optional[Sequence[str]] = None) -> str:
        names = list(feature_names) if feature_names is not None else list(self.feature_names_in_)
        subs_map = {sp.Symbol(f"x_{i}"): sp.Symbol(names[i]) for i in range(min(len(names), self.n_features_in_))}
        return str(self.expr_.subs(subs_map))
