"""Run the fixed two-period, six-test screening design."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

from .data import MARKETS, PERIODS, PreparedData
from .diagnostics import DIRECTIONS, METHODS, SEED, standardize_and_diagnose
from .estimators import Jidt, permutation_p_value, surrogate_orders


DEFAULT_SURROGATES = 1000
ALPHA = 0.05


@dataclass(frozen=True)
class Experiment:
    tables: dict[str, pd.DataFrame]
    standardized: dict[str, pd.DataFrame]
    windows: dict[str, int]
    te_wrapper_absolute_error: float


def holm_adjust(p_values) -> np.ndarray:
    """Apply Holm's step-down correction to a single family of p-values."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not values.size or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Holm correction requires a nonempty vector of p-values in [0, 1].")
    return multipletests(values, method="holm")[1]


def _descriptive(samples):
    rows = []
    for period, frame in samples.items():
        for market in MARKETS:
            x = frame[market]
            rows.append({
                "period": period, "market": market, "n": len(x),
                "first_date": frame.index[0].date(), "last_date": frame.index[-1].date(),
                "segments": frame.segment.nunique(), "mean_daily": x.mean(),
                "sd_daily": x.std(), "annualised_volatility": x.std() * np.sqrt(252),
                "min": x.min(), "max": x.max(), "skew": x.skew(), "excess_kurtosis": x.kurt(),
            })
    return pd.DataFrame(rows)


def run_experiment(data: PreparedData, jidt: Jidt, count: int = DEFAULT_SURROGATES) -> Experiment:
    """Compute observed estimates, both surrogate families, and diagnostics."""
    samples = {period: data.samples[period] for period in PERIODS}
    standardized, windows, diagnostics, acf = standardize_and_diagnose(samples)
    primary_rows = []
    surrogate_frames = []
    corr = []
    first_period = next(iter(PERIODS))
    intact = max((block for _, block in standardized[first_period].groupby("segment")), key=len)
    _, manual, _, _ = jidt.estimate(intact, window=windows[first_period])
    wrapped = jidt.baseline_te_wrapper(intact, *DIRECTIONS[0], 4, windows[first_period])
    if not np.isclose(manual, wrapped, atol=1e-10, rtol=0):
        raise RuntimeError("Baseline TE tuples disagree with the JIDT TE wrapper on an intact block.")

    tests = (("MI", *MARKETS), *(("TE", *direction) for direction in DIRECTIONS))
    for period_index, (period, frame) in enumerate(standardized.items()):
        window = windows[period]
        observed_pearson = pearsonr(samples[period].SPX, samples[period].GLD)
        corr.append({
            "period": period, "pearson_r": observed_pearson.statistic, "n": len(frame),
            "pearson_iid_p_descriptive_only": observed_pearson.pvalue,
        })
        for test_index, (measure, source, target) in enumerate(tests):
            calculator, estimate, blocks, _ = jidt.estimate(
                frame, measure, source, target, window=window
            )
            identifiers = {"period": period, "measure": measure, "source": source, "target": target}
            row = {
                **identifiers, "estimate_nats": estimate, "n_effective": sum(blocks),
                "analysis_role": "primary_screening",
                "surrogate_variable": "GLD (second MI variable)" if measure == "MI" else "source-history vector",
                "knn": 4, "window": window, "delay": 0 if measure == "MI" else 1,
            }
            seed = SEED + period_index * 100 + test_index
            for method in METHODS:
                orders = surrogate_orders(blocks, seed, method, window, count)
                values, native_p = jidt.significance(calculator, measure, orders)
                p, exceedances = permutation_p_value(estimate, values)
                row.update({
                    f"{method}_p_mc": p, f"{method}_p_jidt": native_p,
                    f"{method}_exceedances": exceedances, f"{method}_null_mean": values.mean(),
                    f"{method}_null_sd": values.std(ddof=1) if len(values) > 1 else np.nan,
                    f"{method}_null_q025": np.quantile(values, 0.025),
                    f"{method}_null_q975": np.quantile(values, 0.975),
                })
                surrogate_frames.append(pd.DataFrame({
                    **identifiers, "method": method, "surrogate_id": np.arange(len(values)),
                    "estimate_nats": values,
                }))
            primary_rows.append(row)

    primary = pd.DataFrame(primary_rows)
    primary["p_holm_primary"] = holm_adjust(primary.permutation_p_mc)
    primary["reject_primary_05"] = primary.p_holm_primary <= ALPHA
    primary["p_holm_shift_sensitivity"] = holm_adjust(primary.circular_shift_p_mc)
    net = []
    for period in PERIODS:
        te = primary.query('period == @period and measure == "TE"').set_index("source")
        net.append({
            "period": period, "net_te_nats": te.loc["SPX", "estimate_nats"] - te.loc["GLD", "estimate_nats"],
            "interpretation": "descriptive difference without an asymmetry test",
        })
    return Experiment({
        "primary_results": primary,
        "surrogate_distributions": pd.concat(surrogate_frames, ignore_index=True),
        "diagnostics": diagnostics,
        "autocorrelations": acf,
        "descriptive_statistics": _descriptive(data.samples),
        "pearson_results": pd.DataFrame(corr),
        "net_te": pd.DataFrame(net),
    }, standardized, windows, abs(manual - wrapped))
