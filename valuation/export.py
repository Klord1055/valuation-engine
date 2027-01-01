"""Downloads that open safely in a spreadsheet."""
from __future__ import annotations

import unicodedata
import re

import pandas as pd

FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r", "\n")


def neutralise_formula(v):
    """Inspect display prefixes without changing ordinary text or numeric cells."""
    if not isinstance(v, str):
        return v
    for char in v:
        if unicodedata.normalize("NFKC", char).startswith(FORMULA_STARTS):
            if re.fullmatch(r" *[+-]\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%? *", v):
                return v
            return "'" + v
        if not char.isspace() and unicodedata.category(char) not in ("Cc", "Cf"):
            break
    return v


def safe_csv(df: pd.DataFrame) -> str:
    out = df.copy()
    for pos, (_, column) in enumerate(out.items()):
        if not pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_datetime64_any_dtype(column):
            out.isetitem(pos, column.map(neutralise_formula))
    out.columns = [neutralise_formula(str(c)) for c in out.columns]
    return out.to_csv(index=False, lineterminator="\r\n")
