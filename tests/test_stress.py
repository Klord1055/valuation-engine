"""Stress inputs for the valuation model: random companies across the app's slider ranges, extremes and bad peers."""
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from valuation.model import (SAMPLE_PEERS, Assumptions, blended_dcf, comps_value, dcf, forecast, lbo,
                             max_entry_multiple, monte_carlo, recommendation, solve_shift, tornado, validate, wacc)

RANDOM_COMPANIES = 400


def random_company(rng) -> Assumptions:
    g1, g5, m1, m5 = rng.uniform(-0.2, 0.6), rng.uniform(-0.1, 0.4), rng.uniform(0, 0.7), rng.uniform(0, 0.7)
    return replace(Assumptions(), revenue0=float(rng.choice([1, 50, 500, 1e6])), growth=tuple(np.linspace(g1, g5, 5)),
                   ebitda_margin=tuple(np.linspace(m1, m5, 5)), da_pct=rng.uniform(0, .2), capex_pct=rng.uniform(0, .3),
                   nwc_pct=rng.uniform(-.1, .4), tax_rate=rng.uniform(0, .4), risk_free=rng.uniform(0, .08),
                   beta=rng.uniform(.2, 2.5), erp=rng.uniform(.03, .08), pre_tax_cost_debt=rng.uniform(.02, .14),
                   debt=float(rng.choice([0, 300, 1e6])), cash=float(rng.choice([0, 80, 1e6])),
                   shares=float(rng.choice([1, 50, 20000])), price=float(rng.choice([0.5, 19.5, 5000])),
                   terminal_growth=rng.uniform(0, .05), exit_multiple=rng.uniform(4, 25))


def test_random_companies_in_slider_ranges_never_crash_or_go_infinite():
    rng = np.random.default_rng(5)
    ran = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for _ in range(RANDOM_COMPANIES):
            a = random_company(rng)
            assert validate(a) == []
            if wacc(a)["wacc"] <= a.terminal_growth + 0.005:
                continue
            ran += 1
            values = [dcf(a)["per_share"], dcf(a, method="exit")["per_share"], blended_dcf(a),
                      comps_value(a, SAMPLE_PEERS)["EV/EBITDA"]["mid"], *tornado(a)["Swing"], *monte_carlo(a, n=200)]
            assert np.all(np.isfinite(values))
            solve_shift(a, a.price, "growth")
            recommendation(blended_dcf(a), a.price, 0.5)
            if forecast(a).iloc[0]["EBITDA"] > 0:
                assert np.isfinite(lbo(a, 10, 4, .08, 10)["moic"])
                max_entry_multiple(a, 4, .08, 10, .2)
    assert ran > RANDOM_COMPANIES * 0.8


@pytest.mark.parametrize("peers", [
    pd.DataFrame({"EV/EBITDA": [np.inf, 1e308, 8, 10], "EV/Revenue": ["x", None, -1, 2]}),
    pd.DataFrame({"Peer": []}),
    pd.DataFrame({"EV/EBITDA": ["=cmd|' /C calc'!A0", "12"]}),
])
def test_bad_peer_tables_give_finite_values_or_none(peers):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = comps_value(Assumptions(), peers)
    for v in out.values():
        assert np.isnan(v["mid"]) or np.isfinite(v["mid"])


def test_infinite_and_absurd_multiples_are_ignored():
    peers = pd.DataFrame({"EV/EBITDA": [np.inf, 1e308, 8, 10, 12, 14]})
    assert comps_value(Assumptions(), peers)["EV/EBITDA"]["multiple"] == 11


@pytest.mark.parametrize("change", [dict(growth=(-0.99,) * 5), dict(ebitda_margin=(-0.5,) * 5),
                                    dict(ebitda_margin=(0.95,) * 5), dict(debt=1e9), dict(terminal_growth=0.0925)])
def test_extreme_but_valid_companies_still_value(change):
    a = replace(Assumptions(), **change)
    assert validate(a) == []
    assert np.isfinite(blended_dcf(a)) and np.isfinite(monte_carlo(a, n=200)).all()


def test_simulation_repeats_exactly():
    assert np.array_equal(monte_carlo(Assumptions()), monte_carlo(Assumptions()))
