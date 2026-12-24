# Failure log

| # | Found by | What went wrong | Evidence before the fix | Fix | Now |
|---|---|---|---|---|---|
| F1 | recommendation_thresholds | Exactly 15% upside came out HOLD, not BUY | 115 vs 100 gives 1.15 - 1 = 0.1499999 in floating point | Upside is rounded to 9 places before the comparison | Pass |
| F2 | monte_carlo_no_uncertainty_matches_dcf | The simulation clipped margins at 0% while the plain DCF did not, so a loss making year got two different values | With no uncertainty, draws were $0.40 a share away from the DCF | One `clip_margin` with the same -50% to 95% bounds in both paths, and inputs outside it are rejected | Pass |
| F3 | validation_stops_bad_inputs | Assumptions were never checked: zero shares gave an infinite share price, 3 growth years against 5 margins silently became a 3 year model, a 150% tax rate ran | Per share value `inf`; forecast of 3 years; per share -$39.97 at 150% tax | `validate()` returns plain errors and the app stops on them; `forecast` refuses mismatched years | Pass |
| F5 | review, validation_accepts_good_inputs_and_rejects_blanks | A blank (NaN) input passed validation and flowed into every number | `validate(price=nan)` returned no errors | `validate` stops any input that is not a finite number | Pass |
| F4 | test_summary_csv_neutralises_formulas_but_keeps_numbers | The one page summary CSV wrote the company name as typed, so a name starting with = ran as a formula in Excel | `=HYPERLINK(...)` written as is | `safe_csv` adds an apostrophe to formula text and leaves numbers like +12.5% alone | Pass |

## Open

| # | What | Why it is open |
|---|---|---|
| O1 | The Streamlit page itself was not started in this workspace | Streamlit is not installed here, and installing a project's listed packages waits on Klord's yes. The page calls `validate` and `safe_csv`, which the tests cover |

## Stress round (Dec 24 2026)

| Id | Input | Before | Now | Test |
|---|---|---|---|---|
| S1 | Peer multiple of infinity or 1e308 | numpy warning, peer median could come out not a number | Ignored; only finite multiples from 0 to 1,000 count | test_infinite_and_absurd_multiples_are_ignored, test_bad_peer_tables_give_finite_values_or_none |

Held without changes: 400 random companies across every slider range (tests) and 2,775 in the probe gave no crash and no infinite value; growth of minus 99%, margins at both bounds, $1B debt and terminal growth just under the discount rate all value; 5 x 10,000 simulations in 0.01 s and repeat runs are identical; peer tables with text, blanks or formula strings return no value without error.
