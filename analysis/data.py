"""Validate daily prices and form returns on adjacent XNYS sessions."""

from dataclasses import dataclass
from pathlib import Path

import exchange_calendars
import numpy as np
import pandas as pd


MARKETS = ("SPX", "GLD")
PRICE_COLUMNS = ("Date", *MARKETS, "USO", "SLV", "EUR/USD")
PERIODS = {
    "Pre-pandemic": ("2018-01-01", "2019-12-31"),
    "Pandemic": ("2020-01-01", "2021-12-31"),
}


@dataclass(frozen=True)
class PreparedData:
    prices: pd.DataFrame
    grid: pd.DataFrame
    returns: pd.DataFrame
    excluded: pd.DataFrame
    missing: pd.DatetimeIndex
    samples: dict[str, pd.DataFrame]


def prepare_data(path: str | Path, *, calendar=None) -> PreparedData:
    """Require valid supplied rows and leave entirely missing sessions unfilled."""
    prices = pd.read_csv(path)
    if tuple(prices.columns) != PRICE_COLUMNS or prices.empty:
        raise ValueError("Expected nonempty prices with columns: " + ", ".join(PRICE_COLUMNS))
    prices["Date"] = pd.to_datetime(prices["Date"], format="%Y-%m-%d", errors="raise")
    if prices["Date"].isna().any() or prices["Date"].duplicated().any():
        raise ValueError("Price dates must be present and unique.")
    prices = prices.sort_values("Date").set_index("Date").apply(pd.to_numeric, errors="raise")
    if not np.isfinite(prices.to_numpy()).all() or not (prices.to_numpy() > 0).all():
        raise ValueError("All supplied price cells must be finite and positive.")

    if calendar is None:
        calendar = exchange_calendars.get_calendar(
            "XNYS",
            start=prices.index[0] - pd.Timedelta(days=31),
            end=prices.index[-1] + pd.Timedelta(days=31),
        )
    sessions = calendar.sessions_in_range(prices.index[0], prices.index[-1]).tz_localize(None)
    if not prices.index.difference(sessions).empty:
        raise ValueError("Supplied dates outside the XNYS calendar require review.")
    missing = sessions.difference(prices.index)
    grid = prices.reindex(sessions).rename_axis("Date")

    returns_grid = np.log(grid.loc[:, list(MARKETS)]).diff()
    valid = returns_grid.notna().all(axis=1)
    returns = returns_grid.loc[valid].copy()
    returns["segment"] = (~valid).cumsum().loc[valid].to_numpy()
    reasons = pd.Series("missing prior-session price", index=grid.index)
    reasons.loc[grid[list(MARKETS)].isna().any(axis=1)] = "missing current price"
    reasons.iloc[0] = "first observation: no prior price"
    excluded = reasons.loc[~valid].rename("reason").reset_index()

    samples = {"Full history": returns}
    samples.update({name: returns.loc[start:end].copy() for name, (start, end) in PERIODS.items()})
    return PreparedData(prices, grid, returns, excluded, missing, samples)
