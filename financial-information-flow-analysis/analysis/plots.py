"""Render historical research chart types from the current run's data."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import MARKETS, PERIODS
from .experiment import ALPHA


MARKET_COLORS = {"SPX": "#1B5670", "GLD": "#A46416"}
DIRECTION_COLORS = ("#1B5670", "#A46416")


def _save(fig, folder, name):
    fig.savefig(folder / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_figures(data, tables, folder):
    folder.mkdir()
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    daily = np.log(data.grid[list(MARKETS)]).diff()
    for market, color in MARKET_COLORS.items():
        axes[0].plot(daily.index, daily[market] * 100, lw=0.65, color=color, label=market)
        vol = daily[market].rolling(21, min_periods=21).std() * np.sqrt(252) * 100
        axes[1].plot(vol.index, vol, lw=1, color=color, label=market)
    for ax in axes:
        for (start, end), color in zip(
            PERIODS.values(), ["#6B777A", "#C97155"], strict=True
        ):
            ax.axvspan(np.datetime64(start), np.datetime64(end), color=color, alpha=0.12)
        ax.legend(loc="upper left")
    axes[0].set(
        title=f"SPX index and GLD ETF · {daily.index[0].date()} to {daily.index[-1].date()}",
        ylabel="Daily log return (%)",
    )
    axes[1].set(ylabel="21-session annualised volatility (%)", xlabel="XNYS session")
    _save(fig, folder, "01_returns_volatility.png")

    acf = tables["autocorrelations"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    for i, period in enumerate(PERIODS):
        for j, kind in enumerate(("return", "squared_return")):
            ax = axes[i, j]
            for market in MARKETS:
                series = acf.query("period == @period and kind == @kind and market == @market")
                ax.plot(series.lag, series.acf, color=MARKET_COLORS[market], marker=".", label=market)
            for sign in (-1, 1):
                ax.plot(series.lag, sign * series.threshold, color="#6B777A", ls="--", lw=0.75)
            ax.axhline(0, color="#39454A", lw=0.6)
            ax.set(title=f"{period} · {kind.replace('_', ' ')}", ylabel="ACF", xlabel="Session lag")
    axes[0, 0].legend()
    _save(fig, folder, "02_autocorrelations.png")

    primary = tables["primary_results"]
    surrogates = tables["surrogate_distributions"]
    labels = ["Same-day MI", "TE · SPX → GLD", "TE · GLD → SPX"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, period in zip(axes, PERIODS, strict=True):
        rows = primary.query("period == @period")
        ax.bar(labels, rows.estimate_nats, color=["#537881", *DIRECTION_COLORS])
        ax.axhline(0, color="#39454A", lw=0.7)
        ax.set_title(period)
        ax.tick_params(axis="x", labelrotation=17)
        for i, p in enumerate(rows.p_holm_primary):
            ax.annotate(f"Holm p = {p:.3f}", (i, rows.estimate_nats.iloc[i]), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.margins(y=0.25)
    axes[0].set_ylabel("KSG estimate (nats)")
    fig.suptitle("Fixed-design information estimates")
    _save(fig, folder, "03_primary_information.png")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for i, (ax, row) in enumerate(zip(axes.flat, primary.itertuples(), strict=True)):
        part = surrogates[
            (surrogates.period == row.period) & (surrogates.measure == row.measure)
            & (surrogates.source == row.source) & (surrogates.method == "permutation")
        ]
        ax.hist(part.estimate_nats, bins=min(30, len(part)), color="#8AB0BC", edgecolor="white")
        ax.axvline(row.estimate_nats, color="#B25635", lw=2, label="Observed")
        ax.set(
            title=f"{row.period} · {labels[i % 3]}", xlabel="Surrogate estimate (nats)", ylabel="Count"
        )
    axes[0, 0].legend()
    fig.suptitle("Primary permutation screening distributions")
    _save(fig, folder, "04_surrogate_nulls.png")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    x = np.arange(len(primary))
    ax.scatter(x - 0.12, primary.permutation_p_mc, label="Raw Monte Carlo", color="#1B5670")
    ax.scatter(x + 0.12, primary.p_holm_primary, label="Holm-adjusted", color="#A46416")
    ax.axhline(ALPHA, color="#6B777A", ls="--", label="α = 0.05")
    ax.set(
        title="Primary screening p-values", ylabel="p-value", ylim=(-0.03, 1.08),
        xticks=x, xticklabels=[f"{row.period}\n{labels[i % 3]}"
                              for i, row in enumerate(primary.itertuples())],
    )
    ax.legend()
    _save(fig, folder, "primary_p_values.png")

    if "mi_null_window_audit" in tables:
        _save_exploratory(tables, folder)


def _save_exploratory(tables, folder):
    sens = tables["sensitivity_results"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for i, period in enumerate(PERIODS):
        for ax, (check, key, label) in zip(axes[i], (
            ("knn", "knn", "Number of neighbours"),
            ("window", "window", "Temporal exclusion"),
            ("delay_auto", "delay", "Transfer delay"),
        ), strict=True):
            for market, color in MARKET_COLORS.items():
                rows = sens.query("period == @period and check == @check and source == @market")
                ax.plot(rows[key], rows.estimate_nats, "o-", color=color, label=f"{market} source")
            ax.axhline(0, color="#39454A", lw=0.7)
            ax.set(title=f"{period} · {label}", xlabel=label, ylabel="TE (nats)")
    axes[0, 0].legend()
    _save(fig, folder, "05_sensitivity.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    ais = tables["ais_history_scan"]
    for ax, period in zip(axes, PERIODS, strict=True):
        for market, color in MARKET_COLORS.items():
            rows = ais.query("period == @period and market == @market")
            ax.plot(rows.history, rows.ais_nats, "o-", color=color, label=market)
        ax.axhline(0, color="#39454A", lw=0.7)
        ax.set(title=period, xlabel="History length (session spacing = 1)", ylabel="AIS (nats)")
    axes[0].legend()
    _save(fig, folder, "06_ais_history.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    mi_sens = tables["mi_sensitivity_results"]
    for ax, period in zip(axes, PERIODS, strict=True):
        rows = mi_sens.query('period == @period and check == "window"')
        ax.plot(rows.window, rows.estimate_nats, "o-", color="#1B5670")
        ax.axhline(0, color="#39454A", lw=0.7)
        ax.set(title=period, xlabel="Temporal exclusion window", ylabel="Same-day MI (nats)")
    fig.suptitle("Exploratory MI window sensitivity")
    _save(fig, folder, "07_mi_sensitivity.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    audit = tables["mi_null_window_audit"]
    for ax, period in zip(axes, PERIODS, strict=True):
        d = audit.query('period == @period and method == "permutation"').sort_values("window")
        ax.plot(d.window, d.observed_nats, "o-", label="Observed")
        ax.plot(d.window, d.null_mean_nats, "s--", label="Mean shuffled estimate")
        ax.plot(d.window, d.normalisation_delta_nats, "^:", label="Diagnostic offset")
        ax.axhline(0, color="#39454A", lw=0.7)
        ax.set(title=period, xlabel="Temporal exclusion window", ylabel="MI / diagnostic offset (nats)")
    axes[0].legend()
    fig.suptitle("Post-hoc MI diagnostic with matched reorderings")
    _save(fig, folder, "08_mi_null_window_audit.png")
