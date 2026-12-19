"""Time-series diagnostics and exploratory checks for the historical design."""

import numpy as np
import pandas as pd
from scipy.special import digamma
from statsmodels.tsa.stattools import adfuller

from .data import MARKETS
from .estimators import BASELINE_EMBEDDING, permutation_p_value, surrogate_orders


SEED = 5030
METHODS = ("permutation", "circular_shift")
DIRECTIONS = (("SPX", "GLD"), ("GLD", "SPX"))
AUDIT_COUNT = 199


def segmented_acf(frame, market, squared=False, maxlag=30):
    series = frame[market] ** 2 if squared else frame[market]
    mean = series.mean()
    variance = series.var(ddof=0)
    if variance == 0 or not np.isfinite(variance):
        raise ValueError(f"{market} needs nonconstant paired returns for ACF diagnostics.")
    blocks = [series.loc[group.index].to_numpy() for _, group in frame.groupby("segment")]
    rows = []
    for lag in range(1, maxlag + 1):
        products = [
            (x[:-lag] - mean) * (x[lag:] - mean) for x in blocks if len(x) > lag
        ]
        if not products:
            break
        values = np.concatenate(products)
        rows.append({
            "lag": lag, "acf": values.mean() / variance, "n_pairs": len(values),
            "threshold": 1.96 / np.sqrt(len(values)),
        })
    if len(rows) < 3:
        raise ValueError("At least three valid ACF lags per period are required.")
    return pd.DataFrame(rows)


def _cutoff(acf):
    within = (acf.acf.abs() <= acf.threshold).to_numpy()
    for index in range(len(within) - 2):
        if within[index:index + 3].all():
            return index
    return int(acf.lag.max())


def standardize_and_diagnose(samples):
    """Use within-block ACF and ADF diagnostics, and externally scale each period."""
    diagnostics = []
    all_acf = []
    windows = {}
    standardized = {}
    for period_index, (period, frame) in enumerate(samples.items()):
        if frame.empty:
            raise ValueError(f"No paired returns fall within the {period} period.")
        largest = max((block for _, block in frame.groupby("segment")), key=len)
        raw_cutoffs = []
        z = frame.copy()
        for market_index, market in enumerate(MARKETS):
            raw = segmented_acf(frame, market)
            squared = segmented_acf(frame, market, squared=True)
            raw_cutoffs.append(_cutoff(raw))
            adf = adfuller(largest[market], regression="c", autolag="AIC", result_object=False)
            diagnostics.append({
                "period": period, "market": market, "acf_cutoff": _cutoff(raw),
                "squared_acf_cutoff": _cutoff(squared), "adf_statistic": adf[0],
                "adf_p": adf[1], "adf_lags": adf[2], "adf_nobs": adf[3],
                "adf_segment_start": largest.index[0].date(),
                "adf_segment_end": largest.index[-1].date(),
            })
            all_acf.extend([
                raw.assign(period=period, market=market, kind="return"),
                squared.assign(period=period, market=market, kind="squared_return"),
            ])
            values = frame[market]
            jitter = np.random.default_rng(SEED + period_index * 10 + market_index)
            z[market] = (values - values.mean()) / values.std(ddof=1) + jitter.normal(0, 1e-8, len(z))
        windows[period] = max(1, *raw_cutoffs)
        standardized[period] = z
    return standardized, windows, pd.DataFrame(diagnostics), pd.concat(all_acf, ignore_index=True)


def _independent_ksg1_mi(x, y, window, knn=4):
    """Recount neighbours in max norm to verify the MI implementation."""
    x = np.asarray(x)
    y = np.asarray(y)
    times = np.arange(len(x))
    eligible = np.abs(times[:, None] - times[None, :]) > window
    dx = np.abs(x[:, None] - x[None, :])
    dy = np.abs(y[:, None] - y[None, :])
    distance = np.where(eligible, np.maximum(dx, dy), np.inf)
    radii = np.partition(distance, knn - 1, axis=1)[:, knn - 1]
    nx = ((dx < radii[:, None]) & eligible).sum(axis=1)
    ny = ((dy < radii[:, None]) & eligible).sum(axis=1)
    estimate = digamma(knn) + digamma(len(x)) - np.mean(digamma(nx + 1) + digamma(ny + 1))
    offset = digamma(len(x)) - np.mean(digamma(eligible.sum(axis=1) + 1))
    return float(estimate), float(offset)


def _mi_window_audit(jidt, standardized, windows, primary, surrogates):
    audit = []
    checks = []
    recenter = []
    for period_index, (period, frame) in enumerate(standardized.items()):
        window = windows[period]
        blocks = frame.groupby("segment", sort=False).size().tolist()
        orders = {
            method: surrogate_orders(blocks, SEED + 900 + period_index, method, window, AUDIT_COUNT)
            for method in METHODS
        }
        for tested_window in sorted({0, 1, 5, 10, window}):
            c, estimate, _, _ = jidt.estimate(frame, "MI", window=tested_window)
            manual, delta = _independent_ksg1_mi(frame.SPX, frame.GLD, tested_window)
            checks.append((period, tested_window, "observed", estimate, manual, abs(estimate - manual)))
            for method, method_orders in orders.items():
                values, _ = jidt.significance(c, "MI", method_orders)
                for i in range(2):
                    permuted = frame.GLD.to_numpy()[method_orders[i]]
                    manual, _ = _independent_ksg1_mi(frame.SPX, permuted, tested_window)
                    checks.append((
                        period, tested_window, f"{method}_{i}", values[i], manual, abs(values[i] - manual)
                    ))
                row = _recenter_row(estimate, values, delta)
                audit.append({
                    "period": period, "method": method, "window": tested_window,
                    "knn": 4, "n_effective": len(frame), "analysis_role": "post_hoc_diagnostic",
                    "null_sd_nats": values.std(ddof=1), **row,
                })
        primary_row = primary.query('period == @period and measure == "MI"').iloc[0]
        values = surrogates.query(
            'period == @period and measure == "MI" and method == "permutation"'
        ).estimate_nats.to_numpy()
        _, delta = _independent_ksg1_mi(frame.SPX, frame.GLD, window)
        recenter.append({"period": period, "window": window, **_recenter_row(
            primary_row.estimate_nats, values, delta
        )})
    comparisons = pd.DataFrame(
        checks, columns=["period", "window", "sample", "jidt_nats", "independent_nats", "abs_error"]
    )
    if comparisons.abs_error.max() >= 1e-10:
        raise RuntimeError("Independent max-norm KSG-1 counts disagree with JIDT MI.")
    return {
        "mi_null_window_audit": pd.DataFrame(audit),
        "independent_mi_verification": comparisons,
        "mi_primary_recenter_check": pd.DataFrame(recenter),
    }


def _recenter_row(estimate, values, delta):
    before, exceed_before = permutation_p_value(estimate, values)
    after, exceed_after = permutation_p_value(estimate - delta, values - delta)
    if exceed_before != exceed_after:
        raise RuntimeError("Recentring changed an MI permutation rank.")
    return {
        "surrogates": len(values), "observed_nats": estimate, "null_mean_nats": values.mean(),
        "normalisation_delta_nats": delta, "observed_minus_delta_diagnostic": estimate - delta,
        "null_mean_minus_delta_diagnostic": values.mean() - delta,
        "exceedances_before": exceed_before, "exceedances_after": exceed_after,
        "p_mc_before": before, "p_mc_after": after, "p_values_invariant_to_constant_shift": True,
    }


def exploratory_tables(jidt, standardized, windows, primary, surrogates):
    """Run historical exploratory checks without creating confirmatory p-values."""
    embeddings = []
    sensitivity = []
    mi_sensitivity = []
    ais_rows = []
    for period, frame in standardized.items():
        window = windows[period]
        largest = max((block for _, block in frame.groupby("segment")), key=len)
        for source, target in DIRECTIONS:
            _, estimate, blocks, embedding = jidt.estimate(
                frame, "TE", source, target, window=window, auto=True
            )
            embeddings.append({
                "period": period, "source": source, "target": target, "estimate_nats": estimate,
                "n_effective": sum(blocks), "analysis_role": "exploratory_auto_embedding",
                "has_confirmatory_p_value": False, "target_history": embedding[0],
                "target_tau": embedding[1], "source_history": embedding[2], "source_tau": embedding[3],
                "selection_n": len(largest), "history_search_max": 5, "tau_search_max": 1,
                "hits_boundary": 5 in (embedding[0], embedding[2]),
            })
            settings = [("auto_embedding", 4, window, 1, embedding)]
            settings += [("knn", k, window, 1, BASELINE_EMBEDDING) for k in (3, 4, 5, 10)]
            settings += [("window", 4, w, 1, BASELINE_EMBEDDING) for w in sorted({0, 5, 10, window})]
            settings += [("delay_baseline", 4, window, u, BASELINE_EMBEDDING) for u in range(1, 6)]
            settings += [("delay_auto", 4, window, u, embedding) for u in range(1, 6)]
            for check, knn, exclusion, delay, embed in settings:
                _, value, sizes, _ = jidt.estimate(frame, "TE", source, target, knn, exclusion, delay, embed)
                sensitivity.append({
                    "period": period, "source": source, "target": target, "check": check,
                    "knn": knn, "window": exclusion, "delay": delay, "target_history": embed[0],
                    "target_tau": embed[1], "source_history": embed[2], "source_tau": embed[3],
                    "estimate_nats": value, "n_effective": sum(sizes),
                })
        for market in MARKETS:
            for history in range(1, 6):
                value, n = jidt.active_information_storage(largest[market], history, window)
                ais_rows.append({
                    "period": period, "market": market, "history": history,
                    "ais_nats": value, "n_effective": n,
                })
        settings_mi = [("window", 4, w) for w in sorted({0, 1, 5, 10, window})]
        settings_mi += [("knn", k, window) for k in (3, 4, 5, 10)]
        for check, knn, exclusion in settings_mi:
            _, value, sizes, _ = jidt.estimate(frame, "MI", knn=knn, window=exclusion)
            mi_sensitivity.append({
                "period": period, "check": check, "knn": knn, "window": exclusion,
                "estimate_nats": value, "n_effective": sum(sizes),
            })
    return {
        "auto_embeddings": pd.DataFrame(embeddings),
        "sensitivity_results": pd.DataFrame(sensitivity),
        "ais_history_scan": pd.DataFrame(ais_rows),
        "mi_sensitivity_results": pd.DataFrame(mi_sensitivity),
        **_mi_window_audit(jidt, standardized, windows, primary, surrogates),
    }
