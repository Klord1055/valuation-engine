# Valuation Engine known-answer evals

The question these answer: does each valuation method give the textbook number on a case simple enough to check with a calculator?

Every case in `cases.json` carries its working under `hand_calc`. Several are built so the answer is a clean identity a reviewer can see at a glance:

| Case | The answer a reviewer can check |
|---|---|
| Gordon DCF, flat company | Mid year discounting turns five years plus the long run value into one perpetuity: EV = 20 / 10% x 1.10^0.5 = 209.76 |
| Gordon DCF, growing company | One growing perpetuity: EV = 20.6 / (10% - 3%) x 1.10^0.5 = 308.65 |
| Exit multiple DCF | 79.52 of mid year cash plus 160 / 1.10^5 = 99.35 |
| Forecast with tax and working capital | Year 1 FCF 11.375, then 12.375 |
| WACC | 2/3 x 10% + 1/3 x 4.5% = 8.1667% |
| Comps with messy peers | Blank, text and negative multiples ignored; median 11x, not the 12x mean |
| Levered buyout, no tax | Debt 100 to 38.949; MOIC 1.61051 = 1.1^5, IRR exactly 10% |
| All equity buyout | 200 in, 300 out, IRR 8.4472% |
| Buyout with interest tax shield | MOIC 1.075^5, IRR exactly 7.5% |
| Reverse DCF | Price the company at +2 points of growth; the solver finds +2 points again |
| Monte Carlo with no uncertainty | Every draw equals the plain DCF, including a loss making year |
| Bad inputs | Zero shares, mismatched years, 150% tax and 120% margin each get a plain error |
| Good and blank inputs | The default company raises no error; a blank share price is stopped |
| Rate below growth | The model refuses instead of returning a meaningless value |
| BUY, HOLD, SELL lines | Exactly 15% upside is a BUY |

## Run

```bash
python evals/run_evals.py            # score every case
python evals/run_evals.py --swap     # control: wrong answers must fail
python evals/run_evals.py --mutants  # control: planted bugs in model.py must be caught
python evals/run_evals.py --perturb  # control: every answer 0.1% off must fail
python -m pytest -q                  # all of the above as hard gates
```

## Controls

- **Perturbed answers:** every numeric answer is nudged by 0.1%, one at a time, and the case must then fail. 34 of 34 do, so each check can tell the textbook number from a nearly right one.
- **Swapped answers:** each case scored against the next case's answers must fail. 15 of 15 do.
- **Planted bugs:** nine mistakes an analyst could make are written into a copy of `model.py` one at a time (end of year discounting, long run value missing a year of growth, mean instead of median comps, cost of equity without the risk free rate, pre tax debt cost, buyout without interest, buyout forgetting its cash, working capital ignored, simulation clipping margins differently). Each must make at least one case fail. 9 of 9 do.

## Results, December 24, 2026

| Run | Result |
|---|---|
| Known-answer cases | 39 of 39 checks, 15 of 15 cases |
| Same cases on the code before this work | 11 of 15 cases |
| Answers nudged 0.1% | 34 of 34 rejected |
| Swapped answers | 15 of 15 failed, as they must |
| Planted bugs | 9 of 9 caught |
| pytest | 36 passed |

The core math already matched the textbook answers. The four failures were at the edges, listed in [FAILURE_LOG.md](FAILURE_LOG.md).
