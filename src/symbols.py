"""Option symbol parsing shared by the fetchers and the validation checks."""
from __future__ import annotations

import re
from datetime import datetime, timezone

MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
          "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
EXPIRY_RE = re.compile(r"(\d{1,2})([A-Z]{3})(\d{2})")


def expiry_ms(code: str) -> int:
    """Both venues expire options at 08:00 UTC on the expiry date."""
    m = EXPIRY_RE.fullmatch(code)
    day, mon, year = int(m.group(1)), MONTHS[m.group(2)], 2000 + int(m.group(3))
    return int(datetime(year, mon, day, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)


def parse_bybit_symbol(symbol: str) -> tuple[str, int, float, str]:
    base, code, strike, opt_type, _quote = symbol.split("-")
    return base, expiry_ms(code), float(strike), opt_type


def parse_deribit_symbol(name: str) -> tuple[str, int, float, str]:
    base, code, strike, opt_type = name.split("-")
    return base, expiry_ms(code), float(strike), opt_type
