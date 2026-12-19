"""Command-line entry point for a local, user-supplied-data run."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
import tempfile
import time

import jpype
import pandas as pd

from .data import MARKETS, PERIODS, prepare_data
from .diagnostics import AUDIT_COUNT, SEED, exploratory_tables
from .estimators import Jidt
from .experiment import ALPHA, DEFAULT_SURROGATES, run_experiment


PACKAGES = (
    "exchange-calendars", "JPype1", "matplotlib", "numpy", "pandas", "scipy", "statsmodels"
)


def _positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Enter a positive surrogate count.")
    return count


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _data_audit(data):
    return {
        "input_rows": len(data.prices), "calendar": "XNYS", "calendar_sessions": len(data.grid),
        "missing_sessions": [d.date().isoformat() for d in data.missing],
        "duplicate_dates": int(data.prices.index.duplicated().sum()),
        "missing_input_cells": int(data.prices.isna().sum().sum()),
        "nonpositive_prices": int((data.prices <= 0).sum().sum()),
        "valid_full_returns": len(data.returns), "excluded_calendar_returns": len(data.excluded),
        "first_price_date": data.prices.index[0].date().isoformat(),
        "last_price_date": data.prices.index[-1].date().isoformat(),
        "samples": {
            name: {
                "return_pairs": len(sample), "first_return_date": sample.index[0].date().isoformat(),
                "last_return_date": sample.index[-1].date().isoformat(),
                "block_sizes": sample.groupby("segment", sort=False).size().tolist(),
            }
            for name, sample in data.samples.items()
        },
    }


def _write_results(folder, args):
    from .plots import save_figures

    started = time.perf_counter()
    settings = {
        "run_type": "full" if args.permutations == DEFAULT_SURROGATES else "smoke",
        "result_provenance": "new_local_run",
        "seed": SEED, "surrogates": args.permutations, "alpha": ALPHA,
        "raw_sha256": _sha256(args.data), "jidt_jar_sha256": _sha256(args.jar),
        "python": platform.python_version(), "system": platform.system(),
        "os_version": platform.release(), "architecture": platform.machine(),
        "packages": {package: importlib.metadata.version(package) for package in PACKAGES},
        "markets": list(MARKETS), "periods": PERIODS,
        "primary_settings": {
            "algorithm": 1, "knn": 4, "histories": [1, 1], "taus": [1, 1],
            "mi_delay": 0, "te_transfer_delay": 1, "jidt_num_threads": 1,
            "jidt_normalise": False, "jidt_noise_level": 0,
            "jitter_standard_deviation": 1e-8, "period_scaling_ddof": 1,
        },
        "surrogate_settings": {
            "mi_reordered_variable": "GLD (second MI variable)",
            "te_reordered_variable": "complete source-history vector",
            "permutation": "pooled uniform random permutation",
            "circular_shift": "within-block sampled rotation with minimum max(6, Theiler window + 1)",
            "p_value": "(1 + count(surrogate >= observed)) / (1 + number of surrogates)",
            "holm_families": "six primary permutations and six shift sensitivity tests separately",
        },
        "exploratory": {"enabled": args.exploratory},
    }
    data = prepare_data(args.data)
    jidt = Jidt(args.jar)
    run = run_experiment(data, jidt, args.permutations)
    tables = run.tables
    if args.exploratory:
        tables.update(exploratory_tables(
            jidt, run.standardized, run.windows, tables["primary_results"],
            tables["surrogate_distributions"],
        ))
        settings["exploratory"].update({
            "auto_embedding_method": "MAX_CORR_AIS", "history_search_max": 5, "spacing_search_max": 1,
            "mi_audit_surrogates_per_setting": AUDIT_COUNT,
            "mi_audit_jidt_max_abs_error": float(tables["independent_mi_verification"].abs_error.max()),
            "mi_recentring_changes_primary_results": False,
        })
    tables["missing_sessions"] = pd.DataFrame({"missing_session": data.missing})
    tables["excluded_returns"] = data.excluded
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    _write_json(folder / "data_audit.json", _data_audit(data))
    save_figures(data, tables, folder / "figures")
    primary = tables["primary_results"]
    fields = [
        "period", "measure", "source", "target", "n_effective", "estimate_nats",
        "permutation_p_mc", "p_holm_primary", "circular_shift_p_mc", "p_holm_shift_sensitivity",
    ]
    notes = [
        f"Run type: {settings['run_type']} ({args.permutations} surrogates per method and test)",
        f"Primary screen rejections at alpha={ALPHA}: {int(primary.reject_primary_05.sum())} of 6",
        "", primary[fields].to_string(index=False), "",
        "Estimates are in nats. The source and target columns for same-day MI denote input order.",
        "The screen compares the observed estimates with their specified surrogate distributions.",
        "TE source surrogates disrupt source-history dependence with the destination history.",
    ]
    if settings["run_type"] == "smoke":
        notes.append("Reduced surrogate counts are intended for execution checks.")
    (folder / "findings.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")

    settings.update({
        "java": jidt.java_version, "theiler_windows": run.windows,
        "te_wrapper_absolute_error": run.te_wrapper_absolute_error,
        "elapsed_seconds": time.perf_counter() - started,
        "outputs": sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()),
    })
    _write_json(folder / "analysis_settings.json", settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the SPX–GLD information flow analysis locally.")
    parser.add_argument("--data", type=Path, required=True, help="Path to the input price CSV.")
    parser.add_argument("--jar", type=Path, required=True, help="Path to the JIDT infodynamics.jar.")
    parser.add_argument("--output", type=Path, required=True, help="New or empty results directory.")
    parser.add_argument(
        "--permutations", type=_positive_int, default=DEFAULT_SURROGATES,
        help="Surrogates per test and method (default: %(default)s). Other counts are smoke runs.",
    )
    parser.add_argument("--exploratory", action="store_true", help="Run the historical exploratory diagnostics.")
    args = parser.parse_args(argv)
    output = args.output
    try:
        if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
            raise ValueError("Select a new or empty results directory.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".information-flow-", dir=output.parent) as staging:
            generated = Path(staging) / "results"
            generated.mkdir()
            _write_results(generated, args)
            generated.rename(output)
    except (OSError, ValueError, RuntimeError, jpype.JException) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1
    print(f"Analysis outputs saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
