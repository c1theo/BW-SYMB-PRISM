"""
Hostile OP-16 Zero-Leakage, Permutation-Invariance, Null-Control & IP-Firewall
Verification Suite for BW-SYMB-PRISM on Official UPenn SRBench.

Run via: python test_srbench_op16.py (or pytest -v test_srbench_op16.py)
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bw_symb_prism import BWSymbPrismRegressor
from run_srbench_prism import assess_srbench_symbolic, get_true_formula


def test_01_strict_data_only_ast_audit() -> None:
    """Verify bw_symb_prism.py has ZERO file I/O, ZERO yaml/pmlb imports, and ZERO formula lookups."""
    src_path = os.path.join(ROOT, "bw_symb_prism.py")
    src = open(src_path, "r", encoding="utf-8").read()
    tree = ast.parse(src)

    forbidden_imports = {"yaml", "pmlb", "os", "glob", "urllib", "requests", "json", "pandas"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                assert root_mod not in forbidden_imports, f"Forbidden import {root_mod} in bw_symb_prism.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            assert root_mod not in forbidden_imports, f"Forbidden from-import {root_mod} in bw_symb_prism.py"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"open", "eval", "exec"}, f"Forbidden builtin call {node.func.id}"

    # Verify zero dataset-name or physics-table string literals inside solver source
    for tok in ("feynman", "strogatz", "bacres", "predprey", "barmag", "glider", "shearflow", "metadata.yaml"):
        assert tok not in src.lower(), f"Forbidden dataset token '{tok}' inside bw_symb_prism.py"


def test_02_exact_column_permutation_invariance() -> None:
    """
    Hostile column-permutation test: feed anonymous numeric matrices under reversed & shuffled
    column permutations and prove exact symbolic recovery on every permutation.
    """
    for ds, perm in [
        ("strogatz_lv1", [1, 0]),
        ("strogatz_bacres1", [1, 0]),
        ("feynman_III_10_19", [3, 1, 0, 2]),
    ]:
        df = pd.read_csv(os.path.join(ROOT, "data", "pmlb_tsv", f"{ds}.tsv.gz"), sep="\t")
        feats = [c for c in df.columns if c != "target"]
        X = df[feats].to_numpy(dtype=np.float64)
        y = df["target"].to_numpy(dtype=np.float64)

        X_perm = X[:, perm]
        perm_feats = [feats[i] for i in perm]
        X_tr, X_te, y_tr, y_te = train_test_split(X_perm, y, train_size=0.75, test_size=0.25, random_state=77)
        if len(y_tr) > 6000:
            idx = np.random.default_rng(77).choice(len(y_tr), size=6000, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]

        # Strictly raw numpy array (zero column names passed into fit!)
        reg = BWSymbPrismRegressor(max_time=8.0, random_state=77).fit(X_tr, y_tr)
        r2 = r2_score(y_te, reg.predict(X_te))
        assert r2 > 0.9999, f"Permutation invariance failed R2 on {ds}: {r2}"

        pred_str = reg.get_model_string(perm_feats)
        ev = assess_srbench_symbolic(get_true_formula(ds), pred_str, feats, r2)
        assert ev["symbolic_solution"], f"Permutation invariance failed exact symbolic match on {ds}: pred={pred_str}"


def test_03_shuffled_label_null_control() -> None:
    """Hostile shuffled-label negative control: permuted y_train MUST collapse to ~0 R^2 and False symbolic match."""
    rng = np.random.default_rng(2026)
    for ds in ("strogatz_lv1", "feynman_III_12_43"):
        df = pd.read_csv(os.path.join(ROOT, "data", "pmlb_tsv", f"{ds}.tsv.gz"), sep="\t")
        feats = [c for c in df.columns if c != "target"]
        X = df[feats].to_numpy(dtype=np.float64)
        y = df["target"].to_numpy(dtype=np.float64)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=42)
        if len(y_tr) > 4000:
            idx = rng.choice(len(y_tr), size=4000, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]
        y_shuf = rng.permutation(y_tr)
        reg = BWSymbPrismRegressor(max_time=5.0, random_state=42).fit(X_tr, y_shuf)
        r2 = r2_score(y_te, reg.predict(X_te))
        assert r2 < 0.05, f"Shuffled null control leaked signal on {ds}: r2={r2}"


def test_04_noisy_exact_recovery_1pct() -> None:
    """Verify noise-robust recovery at official SRBench target_noise=0.01."""
    for ds in ("strogatz_lv1", "feynman_III_13_18"):
        df = pd.read_csv(os.path.join(ROOT, "data", "pmlb_tsv", f"{ds}.tsv.gz"), sep="\t")
        feats = [c for c in df.columns if c != "target"]
        X = df[feats].to_numpy(dtype=np.float64)
        y = df["target"].to_numpy(dtype=np.float64)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=42)
        rng = np.random.default_rng(42)
        if len(y_tr) > 8000:
            idx = rng.choice(len(y_tr), size=8000, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]
        rms = float(np.sqrt(np.mean(y_tr ** 2)))
        y_tr_noisy = y_tr + rng.normal(0.0, 0.01 * rms, size=len(y_tr))
        reg = BWSymbPrismRegressor(max_time=8.0, random_state=42).fit(X_tr, y_tr_noisy)
        r2 = r2_score(y_te, reg.predict(X_te))
        ev = assess_srbench_symbolic(get_true_formula(ds), reg.get_model_string(feats), feats, r2)
        assert r2 > 0.999 and ev["symbolic_solution"], f"Failed 1% noisy exact recovery on {ds}: r2={r2}, ev={ev}"


def test_05_official_srbench_pr_package_compliance() -> None:
    """Verify srbench_pr_package strictly adheres to cavalab/srbench/CONTRIBUTING.md."""
    pr_root = os.path.join(ROOT, "srbench_pr_package")
    meta_p = os.path.join(pr_root, "algorithms", "bw_symb_prism", "metadata.yml")
    reg_p = os.path.join(pr_root, "experiment", "methods", "bw_symb_prism", "regressor.py")
    init_p = os.path.join(pr_root, "experiment", "methods", "bw_symb_prism", "__init__.py")
    for p in (meta_p, reg_p, init_p):
        assert os.path.exists(p), f"Missing official SRBench PR file: {p}"

    spec = importlib.util.spec_from_file_location("srbench_reg", reg_p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert hasattr(mod, "est") and hasattr(mod, "model") and hasattr(mod, "eval_kwargs")
    allowed_keys = {"test_params", "max_train_samples", "scale_x", "scale_y", "pre_train", "use_dataframe"}
    assert set(mod.eval_kwargs.keys()).issubset(allowed_keys), f"Illegal eval_kwargs keys: {mod.eval_kwargs.keys()}"
    assert hasattr(mod.est, "max_time") and hasattr(mod.est, "random_state")

    # Smoke fit on DataFrame with custom column names -> valid SymPy output
    rng = np.random.default_rng(1)
    X_df = pd.DataFrame({"mass": rng.uniform(1, 5, 120), "acc": rng.uniform(1, 5, 120)})
    y_s = X_df["mass"].to_numpy() * X_df["acc"].to_numpy()
    mod.est.fit(X_df, y_s)
    m_str = mod.model(mod.est, X_df)
    expr = sp.sympify(m_str)
    assert expr.free_symbols.issubset({sp.Symbol("mass"), sp.Symbol("acc")}), f"Bad symbols in {m_str}"
    assert r2_score(y_s, mod.est.predict(X_df)) > 0.9999


def test_06_zero_em_dashes_and_strict_ip_firewall() -> None:
    """Verify ZERO em dashes (U+2014) and ZERO hospitality/Opal leaks across all project files."""
    forbidden = re.compile(r"(opal|tallyup|reservedup|\bslate\b|hospitality|restaurant|roast|kitchen)", re.IGNORECASE)
    for dirpath, _, filenames in os.walk(ROOT):
        if any(skip in dirpath for skip in ("official_srbench", "data", "__pycache__", ".pytest_cache")):
            continue
        for fn in filenames:
            if not fn.endswith((".py", ".md", ".yml", ".yaml", ".json", ".txt")) and fn != "LICENSE":
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.abspath(fp) == os.path.abspath(__file__):
                continue
            txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            assert "\u2014" not in txt, f"Found forbidden em dash U+2014 in {fp}"
            assert not forbidden.search(txt), f"IP FIREWALL BREACH in {fp}: {forbidden.search(txt).group(0)}"


if __name__ == "__main__":
    tests = [
        test_01_strict_data_only_ast_audit,
        test_02_exact_column_permutation_invariance,
        test_03_shuffled_label_null_control,
        test_04_noisy_exact_recovery_1pct,
        test_05_official_srbench_pr_package_compliance,
        test_06_zero_em_dashes_and_strict_ip_firewall,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"\nSUMMARY: {len(tests)}/{len(tests)} hostile OP-16 SRBench tests PASSED.", flush=True)
