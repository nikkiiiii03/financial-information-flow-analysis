# Data and reproduction

## Series and provenance

| CSV field | Role |
| --- | --- |
| `Date` | Daily observation date, matched to the XNYS session calendar. |
| `SPX` | S&P 500 Index level. The historical source description identifies this as the closing level. |
| `GLD` | SPDR Gold Shares level, representing gold exposure. The historical source description identifies this as the adjusted close. |
| `USO`, `SLV`, `EUR/USD` | Other inputs in the source schema. The study computes returns and information measures for SPX and GLD. |

The study used `gold_data_2015_25.csv` from a dataset attributed to M. A. Hossain. The historical source description attributes the upstream observations to Yahoo Finance via yfinance. The CSV columns lack adjustment, currency, vendor timestamp and retrieval-date metadata. The field conventions are documented as reported, with independent price-source reconciliation outstanding. [Kaggle dataset](https://www.kaggle.com/datasets/mdanwarhossain200110/gold-price-2015-2025) · [S&P 500 index](https://www.spglobal.com/spdji/en/indices/equity/sp-500/) · [SPDR Gold Shares](https://www.ssga.com/us/en/individual/etfs/spdr-gold-shares-gld)

Obtain the historical CSV under the applicable source terms and use a local copy for analysis. Rights to redistribute the series remain unverified. The date range and row counts below identify the study sample for comparison with a separately obtained dataset.

## Sample construction

The source contains 2,666 rows from 2015-01-02 through 2025-08-14, each with a price for both studied series. The source had unique dates and complete, positive price fields. XNYS calendar alignment identifies 2,670 sessions in that date span. The input omits 2017-07-11, 2017-11-16, 2019-05-22 and 2025-04-21.

Reindex to the session calendar, then compute $r_t=\ln(P_t)-\ln(P_{t-1})$ where both series have prices at both adjacent sessions. The first session lacks a prior price. Each of the four omissions makes two return dates invalid, so 2,661 valid paired returns remain. A missing session breaks the contiguous block used to construct TE tuples. The workflow retains recorded extreme returns and leaves missing prices unfilled.

| Stage | Full history | 2018–2019 | 2020–2021 |
| --- | ---: | ---: | ---: |
| XNYS sessions in date span | 2,670 | 503 | 505 |
| Source price rows | 2,666 | 502 | 505 |
| Valid paired log returns | 2,661 | 501 | 505 |
| Contiguous return blocks | 5 | 2 | 1 |
| Effective observations per same-session MI test | — | 501 | 505 |
| Effective tuples per directional TE test | — | 499 | 504 |

Returns are formed before period filtering, so the first return in a study window can use the prior session's price. Histories for TE are formed after filtering. The 2018–2019 return blocks contain 348 and 153 observations. A one-return history removes one tuple per block, yielding $(348-1)+(153-1)=499$. In 2020–2021 the single block yields $505-1=504$.

![Sample construction. Align 2,666 observed price dates to 2,670 XNYS sessions. Excluding nine invalid return positions leaves 2,661 paired log returns. The 2018–2019 window has 501 MI pairs and 499 TE tuples per direction. The 2020–2021 window has 505 MI pairs and 504 TE tuples per direction.](../assets/sample-construction.png)

## Run locally

The archived experiment recorded Python 3.11.15, Java 25.0.2 and `exchange-calendars` 4.13.2. The [requirements file](../requirements.txt) pins the Python dependencies. Use a JVM that matches your Python architecture and set `JAVA_HOME` if JPype needs help locating it. Obtain `infodynamics.jar` from JIDT's official distribution and make it available at the path supplied to the CLI. The archive identifies the exact JAR by hash. [JIDT releases](https://github.com/jlizier/jidt/releases)

| Historical input | SHA-256 |
| --- | --- |
| `gold_data_2015_25.csv` | `1ccca1ac6b9da9f66ee085b0d5b0e45994c0b2c00e292693424862af43b6890c` |
| `infodynamics.jar` | `2d367c244b729877fdaf0608884cf97ae964a8035c3020215b799812143a5b11` |

Matching both SHA-256 values confirms byte-for-byte agreement with the recorded inputs. If either hash differs, treat the run as a comparison with newly supplied inputs. The upstream release tag for the archived JAR has yet to be verified.

From the repository root, create a virtual environment, install dependencies and run the test suite. Set `JIDT_JAR` to include Java integration tests.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
JIDT_JAR=lib/infodynamics.jar python -m unittest discover -s tests -v
```

Run a small smoke check first. Give each run a fresh or empty output directory.

```bash
python -m analysis \
  --data data/raw/gold_data_2015_25.csv \
  --jar lib/infodynamics.jar \
  --output outputs/smoke \
  --permutations 19
```

Use 1,000 permutations for a full primary run and compare it with the independently archived result.

```bash
python -m analysis \
  --data data/raw/gold_data_2015_25.csv \
  --jar lib/infodynamics.jar \
  --output outputs/full \
  --permutations 1000
```

The CLI writes fresh estimates and *p*-values to `primary_results.csv`, individual surrogate estimates to `surrogate_distributions.csv`, and the run mode, environment and input hashes to `analysis_settings.json`. The 19-permutation run checks execution. Compare a full run with the archived table using the same input hashes and calendar version. Add `--exploratory` to generate historical-style auto-embedding, estimator sensitivity and post-hoc MI diagnostics in a separate run. [Archived historical results](../results/historical_primary.csv)

## Verified reproduction

The refactored code ran against the hash-matched historical CSV and JAR on macOS 26.3 (ARM64), Python 3.11.15 and Java 25.0.2. All 13 automated tests passed with the JAR available. The full run with `--exploratory` completed in about 18.5 seconds with a peak resident set of about 614 MiB on that host.

All 28 fields in each of the six primary result rows matched the historical output. All 12,000 surrogate estimates matched, covering 1,000 permutations and 1,000 circular shifts per test. Recounting upper-tail exceedances and recalculating both Holm adjustments produced the same decisions. The shared numerical fields in the exploratory tables also matched.

Regenerate the p-value figure from the six-row summary with `python scripts/plot_historical_p_values.py`. Run `python scripts/plot_workflows.py` to regenerate both workflow diagrams. The CLI also generates run-specific figures in its output directory.
