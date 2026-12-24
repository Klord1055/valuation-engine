"""Valuation Engine known-answer evals: textbook cases with answers worked out by hand.

    python evals/run_evals.py            score every case, exit 1 if any check fails
    python evals/run_evals.py --swap     control: each case against the next case's answers must FAIL
    python evals/run_evals.py --mutants  control: each planted bug in model.py must be caught
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODEL_FILE = ROOT / "valuation" / "model.py"
CASES_FILE = ROOT / "evals" / "cases.json"
TOL = 1e-6


def load_model(source: str | None = None) -> types.ModuleType:
    mod = types.ModuleType("valuation_model_under_test")
    sys.modules[mod.__name__] = mod
    exec(compile(source or MODEL_FILE.read_text(), str(MODEL_FILE), "exec"), mod.__dict__)
    return mod


def build(M, inputs: dict):
    kw = {k: tuple(v) if isinstance(v, list) else (float("nan") if v == "not a number" else v)
          for k, v in inputs.items()}
    return replace(M.Assumptions(), **kw)


def outputs(M, case: dict) -> dict:
    kind, call = case["kind"], case.get("call", {})
    a = build(M, case.get("inputs", {}))
    if kind == "dcf":
        return M.dcf(a, **call)
    if kind == "forecast":
        f = M.forecast(a)
        return {c: f[c].tolist() for c in f.columns}
    if kind == "wacc":
        return M.wacc(a)
    if kind == "comps":
        c = M.comps_value(a, pd.DataFrame(case["peers"]))
        return {f"{m}.{k}": v for m, d in c.items() for k, v in d.items()}
    if kind == "lbo":
        r = M.lbo(a, **call)
        return {**{k: v for k, v in r.items() if k != "schedule"},
                "ending_debt": float(r["schedule"]["Ending debt"].iloc[-1])}
    if kind == "reverse_dcf":
        target = M.blended_dcf(M._shift(a, dg=call["shift"]))
        return {"found_shift": M.solve_shift(a, target, "growth")}
    if kind == "monte_carlo":
        draws = M.monte_carlo(a, n=200, growth_sd=0, margin_sd=0, wacc_sd=0, tg_sd=0)
        return {"max_gap_to_blended_dcf": float(np.max(np.abs(draws - M.blended_dcf(a))))}
    if kind == "validate_pair":
        return {"good_problems": M.validate(a), "bad_problems": M.validate(build(M, case["bad_inputs"]))}
    if kind == "validate":
        return {"problems": M.validate(a)}
    if kind == "dcf_error":
        try:
            M.dcf(a, **call)
        except Exception as exc:
            return {"raises": type(exc).__name__}
        return {"raises": None}
    if kind == "recommendation":
        return {"calls": [M.recommendation(*args)[0] for args in case["calls"]]}
    raise ValueError(f"unknown case kind {kind}")


def close(expected, actual) -> bool:
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(close(e, x) for e, x in zip(expected, actual))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return math.isfinite(float(actual)) and abs(float(actual) - expected) <= TOL * max(1.0, abs(expected))
        except (TypeError, ValueError):
            return False
    return expected == actual


def score(M, case: dict, expected: dict) -> list[tuple[str, bool, str]]:
    try:
        out = outputs(M, case)
    except Exception as exc:
        return [("no_crash", False, f"{type(exc).__name__}: {exc}")]
    return [(k, k in out and close(v, out[k]), f"expected {v}, got {out.get(k, 'no such field')}")
            for k, v in expected.items()]


def cases() -> list[dict]:
    return json.loads(CASES_FILE.read_text())


def run_suite(M=None) -> list[tuple[str, list]]:
    M = M or load_model()
    return [(c["name"], score(M, c, c["expected"])) for c in cases()]


def run_swaps(M=None) -> list[tuple[str, list]]:
    M, cs = M or load_model(), cases()
    return [(f"{c['name']} vs {cs[(i + 1) % len(cs)]['name']}", score(M, c, cs[(i + 1) % len(cs)]["expected"]))
            for i, c in enumerate(cs)]


def ok(checks) -> bool:
    return bool(checks) and all(passed for _, passed, _ in checks)


def perturbations(case: dict):
    """Every numeric answer nudged by 0.1% (or by 0.001 when it is zero), one at a time."""
    def nudge(v):
        return v + (abs(v) * 0.001 if v else 0.001)
    for k, v in case["expected"].items():
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            yield k, {**case["expected"], k: [nudge(v[0])] + v[1:]}
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield k, {**case["expected"], k: nudge(v)}


def run_perturbations(M=None) -> list[tuple[str, str]]:
    M = M or load_model()
    return [(c["name"], k) for c in cases() for k, wrong in perturbations(c) if ok(score(M, c, wrong))]


def fingerprint(results) -> str:
    return hashlib.sha256(json.dumps(results, default=str).encode()).hexdigest()


MUTANTS = {
    "end of year discounting": ("disc = 1 / (1 + r) ** (years - 0.5)", "disc = 1 / (1 + r) ** years"),
    "long run value drops a year of growth": ('tv = last["FCF"] * (1 + g) / (r - g)', 'tv = last["FCF"] / (r - g)'),
    "comps use the mean, not the median": ("np.median(vals)", "np.mean(vals)"),
    "cost of equity leaves out the risk free rate": ("cost_equity = a.risk_free + a.beta * a.erp", "cost_equity = a.beta * a.erp"),
    "debt cost before tax": ("after_tax_debt = a.pre_tax_cost_debt * (1 - a.tax_rate)", "after_tax_debt = a.pre_tax_cost_debt"),
    "buyout ignores interest": ("interest = debt * rate", "interest = 0.0"),
    "buyout forgets the cash it built": ("equity_out = exit_ev - debt + cash", "equity_out = exit_ev - debt"),
    "working capital change ignored": ("fcf = nopat + da - capex - d_nwc", "fcf = nopat + da - capex"),
    "simulation clips margins differently": ("margin = clip_margin(np.asarray(a.ebitda_margin)[None, :] + dm)",
                                             "margin = np.clip(np.asarray(a.ebitda_margin)[None, :] + dm, 0.0, 0.95)"),
}


def run_mutants() -> dict[str, list[str]]:
    src = MODEL_FILE.read_text()
    caught = {}
    for name, (old, new) in MUTANTS.items():
        if src.count(old) != 1:
            caught[name] = []
            print(f"MUTANT NOT PLANTED (code changed): {name}")
            continue
        M = load_model(src.replace(old, new))
        caught[name] = [n for n, checks in run_suite(M) if not ok(checks)]
    return caught


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--perturb", action="store_true")
    args = ap.parse_args(argv)
    if args.perturb:
        total = sum(len(list(perturbations(c))) for c in cases())
        blind = run_perturbations()
        for name, k in blind:
            print(f"BLIND  {name}: {k} still passes when its answer is 0.1% off")
        print(f"Perturbed answers: {total - len(blind)}/{total} rejected")
        return 1 if blind else 0
    if args.mutants:
        caught = run_mutants()
        for m, hit in caught.items():
            print(f"{'CAUGHT' if hit else 'MISSED'}  {m}: {', '.join(hit) or 'no case failed'}")
        missed = sum(1 for v in caught.values() if not v)
        print(f"\nMutation score: {len(caught) - missed}/{len(caught)} planted bugs caught")
        return 1 if missed else 0
    results = run_swaps() if args.swap else run_suite()
    for name, checks in results:
        print(f"{'PASS' if ok(checks) else 'FAIL'}  {name}: {sum(p for _, p, _ in checks)}/{len(checks)} checks")
        if not args.swap:
            for n, p, d in checks:
                if not p:
                    print(f"      x {n}: {d}")
    if args.swap:
        vacuous = [n for n, c in results if ok(c)]
        print(f"\nSwap control: {len(results) - len(vacuous)}/{len(results)} swapped pairs failed as they must")
        return 1 if vacuous else 0
    total = sum(len(c) for _, c in results)
    passed = sum(p for _, c in results for _, p, _ in c)
    print(f"\nScore: {passed}/{total} checks, {sum(ok(c) for _, c in results)}/{len(results)} cases. "
          f"Fingerprint {fingerprint(results)[:12]}")
    return 0 if all(ok(c) for _, c in results) else 1


if __name__ == "__main__":
    sys.exit(main())
