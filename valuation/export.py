"""Downloads that open safely in a spreadsheet."""
from __future__ import annotations

import pandas as pd

FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def neutralise_formula(v):
    """A text cell a spreadsheet would run as a formula gets a leading apostrophe. Numbers stay numbers."""
    if isinstance(v, str) and v.startswith(FORMULA_STARTS):
        try:
            float(v.replace(",", "").replace("$", "").replace("%", ""))
            return v
        except ValueError:
            return "'" + v
    return v


def safe_csv(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(neutralise_formula)
    return out.to_csv(index=False)
