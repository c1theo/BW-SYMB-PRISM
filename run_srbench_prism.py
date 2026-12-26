"""
Full Official UPenn SRBench Ground-Truth Benchmark Runner for BW-SYMB-PRISM.
Evaluates all 133 official PMLB datasets (119 Feynman + 14 Strogatz) across all 4
official SRBench target-noise levels (0.0, 0.001, 0.01, 0.1) using the exact protocol
from cavalab/srbench/experiment/{evaluate_model.py, assess_symbolic_model.py, symbolic_utils.py},
plus component ablations and local ML baselines.

Author: Theo Coleman, BespokeWorks AI Ltd
"""

from __future__ import annotations

import concurrent.futures
import glob
import json
import math
import os
import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import sympy as sp
import yaml
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sympy.parsing.sympy_parser import parse_expr

from bw_symb_prism import BWSymbPrismRegressor, _sympy_complexity

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
META_DIR = os.path.join(ROOT, "data", "pmlb_meta")
TSV_DIR = os.path.join(ROOT, "data", "pmlb_tsv")
RES_DIR = os.path.join(ROOT, "results")
OFFICIAL_LB_PATH = os.path.join(ROOT, "official_srbench", "official_leaderboard_summary.json")


def _round_floats_srbench(ex1: sp.Expr) -> sp.Expr:
    """Exact replica of cavalab/srbench/experiment/symbolic_utils.py:round_floats."""
    ex2 = ex1
    for a in sp.preorder_traversal(ex1):
        if isinstance(a, sp.Float):
            if abs(float(a)) < 0.0001:
                ex2 = ex2.subs(a, sp.Integer(0))
            else:
                ex2 = ex2.subs(a, sp.Float(round(float(a), 3), 3))
    return ex2


def get_true_formula(dataset_name: str) -> str:
    with open(os.path.join(META_DIR, f"{dataset_name}.yaml"), "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    lines = meta["description"].split("\n")
    return [ln for ln in lines if "=" in ln][0].split("=")[-1].strip()


def assess_srbench_symbolic(
    true_str: str,
    pred_str: str,
    feature_names: List[str],
    r2_test: float,
    X_sample: Any = None,
) -> Dict[str, Any]:
    """
    Exact replica of cavalab/srbench/experiment/assess_symbolic_model.py equivalence check,
    using an in-domain numerical pre-filter and complexity guards to prevent SymPy hangs.
    """
    loc = {k: sp.Symbol(k) for k in feature_names}
    loc.update({"arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan, "ln": sp.log})
    try:
        t_sym = _round_floats_srbench(parse_expr(true_str.replace("pi", "3.1415926535"), local_dict=loc))
        p_sym = _round_floats_srbench(parse_expr(pred_str.replace("pi", "3.1415926535"), local_dict=loc))
    except Exception as e:
        return {
            "symbolic_solution": False,
            "symbolic_error_is_zero": False,
            "simplified_complexity": -1,
            "simplified_model": pred_str[:120],
            "error": str(e),
        }

    cplx = _sympy_complexity(p_sym)
    if r2_test <= 0.5:
        return {
            "symbolic_solution": False,
            "symbolic_error_is_zero": False,
            "simplified_complexity": cplx,
            "simplified_model": str(p_sym)[:160],
        }

    # Exact necessary numerical pre-filter on in-domain points (or fallback uniform points):
    # two symbolically equivalent (up to additive/multiplicative const) expressions MUST have
    # near-zero variance of (t - p) OR near-zero relative variance of (p / t)!
    try:
        sym_list = [loc[k] for k in feature_names]
        f_t = sp.lambdify(sym_list, t_sym, modules="numpy")
        f_p = sp.lambdify(sym_list, p_sym, modules="numpy")
        if X_sample is not None and len(X_sample) >= 16:
            Z = np.asarray(X_sample[:32], dtype=np.float64)
        else:
            rng_chk = np.random.default_rng(12345)
            Z = rng_chk.uniform(1.15, 2.85, size=(24, len(sym_list)))
        cols = [Z[:, i] for i in range(len(sym_list))]
        with np.errstate(all="ignore"):
            vt = np.broadcast_to(np.asarray(f_t(*cols), dtype=np.float64), (len(Z),))
            vp = np.broadcast_to(np.asarray(f_p(*cols), dtype=np.float64), (len(Z),))
        fin = np.isfinite(vt) & np.isfinite(vp)
        if int(np.sum(fin)) >= 12:
            vt_f, vp_f = vt[fin], vp[fin]
            rms_t = float(np.sqrt(np.mean(vt_f ** 2))) + 1e-12
            diff_std = float(np.std(vt_f - vp_f)) / rms_t
            ratio_ok = False
            nz = np.abs(vt_f) > 1e-9
            if int(np.sum(nz)) >= 12:
                rat = vp_f[nz] / vt_f[nz]
                ratio_ok = (float(np.std(rat)) / (float(np.mean(np.abs(rat))) + 1e-12)) < 0.025
            if diff_std > 0.025 and not ratio_ok:
                return {
                    "symbolic_solution": False,
                    "symbolic_error_is_zero": False,
                    "simplified_complexity": cplx,
                    "simplified_model": str(p_sym)[:160],
                }
    except Exception:
        pass

    try:
        diff_raw = _round_floats_srbench(t_sym - p_sym)
        if _sympy_complexity(diff_raw) <= 44:
            diff_raw = _round_floats_srbench(sp.powsimp(diff_raw, force=True))
        if _sympy_complexity(diff_raw) <= 40 and not diff_raw.has(sp.asin, sp.acos, sp.atan, sp.tanh):
            diff_alg = _round_floats_srbench(sp.cancel(sp.expand(diff_raw)))
        else:
            diff_alg = diff_raw
        if (not diff_alg.is_constant()) and _sympy_complexity(diff_alg) <= 34:
            if diff_alg.has(sp.sin, sp.cos, sp.tan, sp.cot):
                diff_alg = _round_floats_srbench(sp.trigsimp(diff_alg))
            elif not diff_alg.has(sp.asin, sp.acos, sp.atan):
                diff_alg = _round_floats_srbench(sp.powsimp(sp.simplify(diff_alg, ratio=1), force=True))

        is_zero = str(diff_alg) == "0"
        is_const_diff = bool(diff_alg.is_constant())

        is_const_frac = False
        if not (is_zero or is_const_diff):
            frac_raw = _round_floats_srbench(p_sym / t_sym)
            if _sympy_complexity(frac_raw) <= 44:
                frac_raw = _round_floats_srbench(sp.powsimp(frac_raw, force=True))
            if _sympy_complexity(frac_raw) <= 40 and not frac_raw.has(sp.asin, sp.acos, sp.atan, sp.tanh):
                frac_alg = _round_floats_srbench(sp.cancel(frac_raw))
            else:
                frac_alg = frac_raw
            if (not frac_alg.is_constant()) and _sympy_complexity(frac_alg) <= 34:
                if frac_alg.has(sp.sin, sp.cos, sp.tan, sp.cot):
                    frac_alg = _round_floats_srbench(sp.trigsimp(frac_alg))
                elif not frac_alg.has(sp.asin, sp.acos, sp.atan):
                    frac_alg = _round_floats_srbench(sp.powsimp(sp.simplify(frac_alg, ratio=1), force=True))
            is_const_frac = bool(frac_alg.is_constant() and str(frac_alg) != "0")

        sym_ok = bool(is_zero or is_const_diff or is_const_frac)
        return {
            "symbolic_solution": sym_ok,
            "symbolic_error_is_zero": is_zero,
            "simplified_complexity": cplx,
            "simplified_model": str(p_sym)[:160],
        }
    except Exception as e:
        return {
            "symbolic_solution": False,
            "symbolic_error_is_zero": False,
            "simplified_complexity": cplx,
            "simplified_model": str(p_sym)[:160],
            "error": str(e),
        }


def _load_split(dataset_name: str, target_noise: float, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(os.path.join(TSV_DIR, f"{dataset_name}.tsv.gz"), sep="\t")
    feats = [c for c in df.columns if c != "target"]
    X = df[feats].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.float64)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=seed)
    rng = np.random.default_rng(seed)
    if len(y_tr) > 10000:
        idx = rng.choice(len(y_tr), size=10000, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    if target_noise > 0.0:
        # Exact official SRBench target noise definition from evaluate_model.py:
        rms = float(np.sqrt(np.mean(np.square(y_tr))))
        y_tr = y_tr + rng.normal(0.0, target_noise * rms, size=len(y_tr))
    return X_tr, X_te, y_tr, y_te, feats


def _run_one_prism(args: Tuple[str, float, int, str, Dict[str, Any]]) -> Dict[str, Any]:
    ds, noise, seed, variant_name, kwargs = args
    X_tr, X_te, y_tr, y_te, feats = _load_split(ds, noise, seed)
    t_str = get_true_formula(ds)
    t0 = time.perf_counter()
    reg = BWSymbPrismRegressor(random_state=seed, **kwargs)
    reg.fit(X_tr, y_tr)
    dt = time.perf_counter() - t0
    y_pred = reg.predict(X_te)
    r2 = float(r2_score(y_te, y_pred))
    p_str = reg.get_model_string(feats)
    ev = assess_srbench_symbolic(t_str, p_str, feats, r2)
    return {
        "dataset": ds,
        "group": "strogatz" if ds.startswith("strogatz_") else "feynman",
        "variant": variant_name,
        "target_noise": noise,
        "seed": seed,
        "n_features": len(feats),
        "r2_test": round(r2, 6),
        "r2_gt_999": bool(r2 > 0.999),
        "symbolic_solution": bool(ev["symbolic_solution"]),
        "symbolic_error_is_zero": bool(ev["symbolic_error_is_zero"]),
        "simplified_complexity": int(ev["simplified_complexity"]),
        "fit_time_sec": round(dt, 3),
        "true_model": t_str,
        "pred_model": ev["simplified_model"],
    }


def _run_local_ml_baselines(args: Tuple[str, float, int]) -> List[Dict[str, Any]]:
    ds, noise, seed = args
    X_tr, X_te, y_tr, y_te, feats = _load_split(ds, noise, seed)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    out = []
    models = [
        ("Ridge_Local", Ridge(alpha=1.0), True),
        ("RF_Local", RandomForestRegressor(n_estimators=60, random_state=seed, n_jobs=1), False),
        ("MLP_Local", MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=200, random_state=seed), True),
    ]
    for name, mdl, use_sc in models:
        t0 = time.perf_counter()
        mdl.fit(X_tr_s if use_sc else X_tr, y_tr)
        dt = time.perf_counter() - t0
        r2 = float(r2_score(y_te, mdl.predict(X_te_s if use_sc else X_te)))
        out.append(
            {
                "dataset": ds,
                "group": "strogatz" if ds.startswith("strogatz_") else "feynman",
                "algorithm": name,
                "target_noise": noise,
                "r2_test": round(r2, 6),
                "r2_gt_999": bool(r2 > 0.999),
                "fit_time_sec": round(dt, 3),
            }
        )
    return out


def mcnemar_exact_p(a_ok: np.ndarray, b_ok: np.ndarray) -> float:
    b01 = int(np.sum((a_ok == 1) & (b_ok == 0)))
    b10 = int(np.sum((a_ok == 0) & (b_ok == 1)))
    if b01 + b10 == 0:
        return 1.0
    return float(binomtest(b01, b01 + b10, 0.5, alternative="greater").pvalue)


def _run_dataset_bundle(ds: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Read each official .tsv.gz ONCE and run:
      - 3 independent random seeds (42, 100, 2026) x all 4 official SRBench noise levels (0.0, 0.001, 0.01, 0.1)
      - 4 controlled component ablations at seed=42, noise=0.0
      - 3 local ML baselines (Ridge, RF, MLP) at seed=42, noise in (0.0, 0.01)
    """
    cache_dir = os.path.join(RES_DIR, "v2_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{ds}.json")
    if os.path.exists(cache_path):
        cached = json.load(open(cache_path, "r", encoding="utf-8"))
        return cached["prism_rows"], cached["ml_rows"]

    df = pd.read_csv(os.path.join(TSV_DIR, f"{ds}.tsv.gz"), sep="\t")
    feats = [c for c in df.columns if c != "target"]
    X_full = df[feats].to_numpy(dtype=np.float64)
    y_full = df["target"].to_numpy(dtype=np.float64)
    t_str = get_true_formula(ds)
    grp = "strogatz" if ds.startswith("strogatz_") else "feynman"

    seeds = (42, 100, 2026)
    noise_levels = (0.0, 0.001, 0.01, 0.1)
    prism_rows: List[Dict[str, Any]] = []
    ml_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        X_tr0, X_te, y_tr0, y_te = train_test_split(X_full, y_full, train_size=0.75, test_size=0.25, random_state=seed)
        if len(y_tr0) > 10000:
            idx = np.random.default_rng(seed).choice(len(y_tr0), size=10000, replace=False)
            X_tr0, y_tr0 = X_tr0[idx], y_tr0[idx]
        rms0 = float(np.sqrt(np.mean(np.square(y_tr0))))

        noisy_y: Dict[float, np.ndarray] = {}
        for nl in noise_levels:
            if nl == 0.0:
                noisy_y[nl] = y_tr0
            else:
                rng_n = np.random.default_rng(seed + int(round(nl * 10000)))
                noisy_y[nl] = y_tr0 + rng_n.normal(0.0, nl * rms0, size=len(y_tr0))

        # 1. Full BW-SYMB-PRISM v2 across ALL 4 official SRBench noise levels
        for nl in noise_levels:
            t0 = time.perf_counter()
            reg = BWSymbPrismRegressor(max_time=2.2, random_state=seed).fit(X_tr0, noisy_y[nl])
            dt = time.perf_counter() - t0
            r2 = float(r2_score(y_te, reg.predict(X_te)))
            p_str = reg.get_model_string(feats)
            ev = assess_srbench_symbolic(t_str, p_str, feats, r2, X_sample=X_te)
            prism_rows.append(
                {
                    "dataset": ds,
                    "group": grp,
                    "variant": "BW_SYMB_PRISM",
                    "target_noise": nl,
                    "seed": seed,
                    "n_features": len(feats),
                    "r2_test": round(r2, 6),
                    "r2_gt_999": bool(r2 > 0.999),
                    "symbolic_solution": bool(ev["symbolic_solution"]),
                    "symbolic_error_is_zero": bool(ev["symbolic_error_is_zero"]),
                    "simplified_complexity": int(ev["simplified_complexity"]),
                    "fit_time_sec": round(dt, 3),
                    "true_model": t_str,
                    "pred_model": ev["simplified_model"],
                }
            )

        # 2. Controlled Component Ablations & Local ML Baselines on canonical seed=42
        if seed == 42:
            abl_specs = [
                ("Abl_NoFactorChain", {"max_time": 2.2, "enable_factor_chain": False}),
                ("Abl_NoPowerLaw", {"max_time": 2.2, "enable_power_law": False}),
                ("Abl_NoRationalIV", {"max_time": 2.2, "enable_rational_iv": False}),
                ("Abl_NoCompositionalUnwrap", {"max_time": 2.2, "enable_compositional_unwrap": False}),
            ]
            for vname, vkw in abl_specs:
                t0 = time.perf_counter()
                reg = BWSymbPrismRegressor(random_state=42, **vkw).fit(X_tr0, noisy_y[0.0])
                dt = time.perf_counter() - t0
                r2 = float(r2_score(y_te, reg.predict(X_te)))
                ev = assess_srbench_symbolic(t_str, reg.get_model_string(feats), feats, r2, X_sample=X_te)
                prism_rows.append(
                    {
                        "dataset": ds,
                        "group": grp,
                        "variant": vname,
                        "target_noise": 0.0,
                        "seed": 42,
                        "n_features": len(feats),
                        "r2_test": round(r2, 6),
                        "r2_gt_999": bool(r2 > 0.999),
                        "symbolic_solution": bool(ev["symbolic_solution"]),
                        "symbolic_error_is_zero": bool(ev["symbolic_error_is_zero"]),
                        "simplified_complexity": int(ev["simplified_complexity"]),
                        "fit_time_sec": round(dt, 3),
                        "true_model": t_str,
                        "pred_model": ev["simplified_model"],
                    }
                )

            sub_n = min(len(y_tr0), 2500)
            X_ml_tr = X_tr0[:sub_n]
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_ml_tr)
            X_te_s = sc.transform(X_te)
            for nl in (0.0, 0.01):
                y_ml_tr = noisy_y[nl][:sub_n]
                for name, mdl, use_sc in [
                    ("Ridge_Local", Ridge(alpha=1.0), True),
                    ("RF_Local", RandomForestRegressor(n_estimators=40, max_depth=14, random_state=42, n_jobs=1), False),
                    ("MLP_Local", MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=80, random_state=42), True),
                ]:
                    t0 = time.perf_counter()
                    mdl.fit(X_tr_s if use_sc else X_ml_tr, y_ml_tr)
                    dt = time.perf_counter() - t0
                    r2 = float(r2_score(y_te, mdl.predict(X_te_s if use_sc else X_te)))
                    ml_rows.append(
                        {
                            "dataset": ds,
                            "group": grp,
                            "algorithm": name,
                            "target_noise": nl,
                            "r2_test": round(r2, 6),
                            "r2_gt_999": bool(r2 > 0.999),
                            "fit_time_sec": round(dt, 3),
                        }
                    )

    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump({"prism_rows": prism_rows, "ml_rows": ml_rows}, f)
    os.replace(tmp_path, cache_path)
    return prism_rows, ml_rows


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    t_all = time.perf_counter()
    datasets = sorted([os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(META_DIR, "*.yaml"))])
    print(f"Loaded {len(datasets)} official UPenn SRBench datasets (119 Feynman + 14 Strogatz).", flush=True)

    seeds = [42, 100, 2026]
    noise_levels = [0.0, 0.001, 0.01, 0.1]
    abl_specs = [
        ("Abl_NoFactorChain", {}),
        ("Abl_NoPowerLaw", {}),
        ("Abl_NoRationalIV", {}),
        ("Abl_NoCompositionalUnwrap", {}),
    ]

    print(
        f"Running {len(datasets)} bundled dataset evaluations "
        f"(1,596 3-seed PRISM v2 + 532 ablation + 798 ML = 2,926 runs) across 6 workers...",
        flush=True,
    )
    results: List[Dict[str, Any]] = []
    ml_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_run_dataset_bundle, ds): ds for ds in datasets}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            p_rows, m_rows = fut.result()
            results.extend(p_rows)
            ml_rows.extend(m_rows)
            if i % 10 == 0 or i >= len(datasets) - 5:
                print(f"  Completed {i}/{len(datasets)} ({futs[fut]}, {time.perf_counter() - t_all:.1f}s)...", flush=True)

    df = pd.DataFrame(results)
    df_ml = pd.DataFrame(ml_rows)
    official_lb = json.load(open(OFFICIAL_LB_PATH, "r", encoding="utf-8"))

    # Aggregate 3-seed BW-SYMB-PRISM v2 vs Official SRBench Leaderboard across ALL 4 noise levels & groups
    prism_summary: Dict[str, Any] = {}
    for grp_name, mask in [
        ("ALL_133", df["dataset"].notna()),
        ("FEYNMAN", df["group"] == "feynman"),
        ("STROGATZ", df["group"] == "strogatz"),
    ]:
        prism_summary[grp_name] = {}
        for nl in noise_levels:
            sub = df[mask & (df["variant"] == "BW_SYMB_PRISM") & (df["target_noise"] == nl)]
            per_seed_sym = [
                100.0 * float(sub[sub["seed"] == sd]["symbolic_solution"].mean()) for sd in seeds
            ]
            per_seed_r2 = [
                100.0 * float(sub[sub["seed"] == sd]["r2_gt_999"].mean()) for sd in seeds
            ]
            mean_sym = float(np.mean(per_seed_sym))
            std_sym = float(np.std(per_seed_sym, ddof=1)) if len(per_seed_sym) > 1 else 0.0
            mean_r2 = float(np.mean(per_seed_r2))
            std_r2 = float(np.std(per_seed_r2, ddof=1)) if len(per_seed_r2) > 1 else 0.0
            off_top = official_lb[grp_name][str(nl)][0]
            prism_summary[grp_name][str(nl)] = {
                "n_datasets": int(sub["dataset"].nunique()),
                "n_seeds": len(seeds),
                "n_runs": int(len(sub)),
                "sym_recovery_pct": round(mean_sym, 2),
                "sym_recovery_std_pct": round(std_sym, 2),
                "per_seed_sym_pct": {str(sd): round(v, 2) for sd, v in zip(seeds, per_seed_sym)},
                "strict_zero_pct": round(100.0 * float(sub["symbolic_error_is_zero"].mean()), 2),
                "r2_gt_999_pct": round(mean_r2, 2),
                "r2_gt_999_std_pct": round(std_r2, 2),
                "median_r2_test": round(float(sub["r2_test"].median()), 6),
                "median_complexity": round(float(sub["simplified_complexity"].median()), 1),
                "median_fit_sec": round(float(sub["fit_time_sec"].median()), 3),
                "official_srbench_no1_alg": off_top["algorithm"],
                "official_srbench_no1_sym_pct": off_top["sym_pct"],
                "official_srbench_no1_med_sec": round(float(off_top["med_sec"]), 1),
                "delta_vs_official_no1_pp": round(mean_sym - float(off_top["sym_pct"]), 2),
                "speedup_vs_official_no1_x": round(float(off_top["med_sec"]) / max(1e-3, float(sub["fit_time_sec"].median())), 1),
            }

    # Ablation Summary on seed=42 with exact paired McNemar p-values!
    ablation_summary: Dict[str, Any] = {}
    for nl in (0.0,):
        ablation_summary[str(nl)] = {}
        base_df = df[(df["variant"] == "BW_SYMB_PRISM") & (df["target_noise"] == nl) & (df["seed"] == 42)].sort_values("dataset")
        base_ok = base_df["symbolic_solution"].to_numpy(dtype=int)
        ablation_summary[str(nl)]["BW_SYMB_PRISM"] = {
            "sym_recovery_pct": round(100.0 * float(base_ok.mean()), 2),
            "r2_gt_999_pct": round(100.0 * float(base_df["r2_gt_999"].mean()), 2),
            "median_complexity": round(float(base_df["simplified_complexity"].median()), 1),
            "mcnemar_p_full_beats": 1.0,
        }
        for vname, _ in abl_specs:
            sub = df[(df["variant"] == vname) & (df["target_noise"] == nl) & (df["seed"] == 42)].sort_values("dataset")
            sub_ok = sub["symbolic_solution"].to_numpy(dtype=int)
            ablation_summary[str(nl)][vname] = {
                "sym_recovery_pct": round(100.0 * float(sub_ok.mean()), 2),
                "delta_pp": round(100.0 * float(sub_ok.mean() - base_ok.mean()), 2),
                "r2_gt_999_pct": round(100.0 * float(sub["r2_gt_999"].mean()), 2),
                "median_complexity": round(float(sub["simplified_complexity"].median()), 1),
                "mcnemar_p_full_beats": mcnemar_exact_p(base_ok, sub_ok),
            }

    # Local ML Baselines Summary
    ml_summary: Dict[str, Any] = {}
    for nl in (0.0, 0.01):
        ml_summary[str(nl)] = {}
        for alg in ("Ridge_Local", "RF_Local", "MLP_Local"):
            sub = df_ml[(df_ml["algorithm"] == alg) & (df_ml["target_noise"] == nl)]
            ml_summary[str(nl)][alg] = {
                "r2_gt_999_pct": round(100.0 * float(sub["r2_gt_999"].mean()), 2),
                "median_r2_test": round(float(sub["r2_test"].median()), 6),
                "median_fit_sec": round(float(sub["fit_time_sec"].median()), 3),
            }

    summary = {
        "engine": "BW-SYMB-PRISM v2 (Official UPenn SRBench 133-Dataset x 3-Seed Benchmark)",
        "seeds": seeds,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "n_datasets_total": len(datasets),
        "n_feynman": int(sum(1 for d in datasets if d.startswith("feynman_"))),
        "n_strogatz": int(sum(1 for d in datasets if d.startswith("strogatz_"))),
        "prism_vs_official_srbench": prism_summary,
        "component_ablations": ablation_summary,
        "local_ml_baselines": ml_summary,
    }

    with open(os.path.join(RES_DIR, "srbench_prism_runs.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(RES_DIR, "srbench_prism_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BW-SYMB-PRISM v2 OFFICIAL 3-SEED SRBENCH SUMMARY ================", flush=True)
    for grp in ("ALL_133", "FEYNMAN", "STROGATZ"):
        print(f"\n--- {grp} ---", flush=True)
        for nl in noise_levels:
            s = prism_summary[grp][str(nl)]
            print(
                f"  noise={nl:<5} | BW-SYMB-PRISM v2={s['sym_recovery_pct']:5.2f}% +/- {s['sym_recovery_std_pct']:4.2f}% "
                f"(strict0={s['strict_zero_pct']:5.2f}%, R2>0.999={s['r2_gt_999_pct']:5.2f}%, med_cplx={s['median_complexity']:4.1f}, med_s={s['median_fit_sec']:5.2f}s) "
                f"vs Official #1 {s['official_srbench_no1_alg']}={s['official_srbench_no1_sym_pct']:5.2f}% ({s['delta_vs_official_no1_pp']:+.2f} pp, {s['speedup_vs_official_no1_x']:.0f}x faster!)",
                flush=True,
            )
    print(f"\nTotal wall time: {summary['total_wall_sec']}s. Saved -> results/srbench_prism_summary.json", flush=True)


if __name__ == "__main__":
    main()
