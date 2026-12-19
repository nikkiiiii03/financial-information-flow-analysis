import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import exchange_calendars as xc
import jpype
import numpy as np
import pandas as pd

from analysis.data import prepare_data
from analysis.estimators import Jidt, permutation_p_value, surrogate_orders, te_tuples
from analysis.experiment import holm_adjust


FIELDS = ('Date', 'SPX', 'GLD', 'USO', 'SLV', 'EUR/USD')
JIDT_JAR = os.environ.get('JIDT_JAR')


def write_prices(path, prices):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for when, spx, gld in prices:
            writer.writerow([when, spx, gld, 30, 18, 1.1])


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'synthetic_prices.csv'

    def test_sorts_dates_and_builds_returns_without_crossing_missing_sessions(self):
        # Memorial Day is a holiday. May 29 is deliberately missing from the fixture.
        write_prices(self.path, [
            ('2019-06-03', 220, 80),
            ('2019-05-24', 100, 40),
            ('2019-06-04', 242, 88),
            ('2019-05-30', 200, 50),
            ('2019-05-28', 110, 44),
            ('2019-05-31', 220, 55),
        ])

        prepared = prepare_data(self.path)

        self.assertTrue(prepared.prices.index.is_monotonic_increasing)
        self.assertEqual(len(prepared.prices), 6)
        self.assertEqual(len(prepared.grid), 7)
        self.assertNotIn(pd.Timestamp('2019-05-27'), prepared.grid.index)
        self.assertEqual(list(prepared.missing), [pd.Timestamp('2019-05-29')])
        self.assertTrue(prepared.grid.loc['2019-05-29', ['SPX', 'GLD']].isna().all())
        self.assertEqual(len(prepared.excluded), 3)
        self.assertEqual(prepared.returns.index.strftime('%Y-%m-%d').tolist(), [
            '2019-05-28', '2019-05-31', '2019-06-03', '2019-06-04',
        ])
        self.assertEqual(prepared.returns.groupby('segment').size().tolist(), [1, 3])
        np.testing.assert_allclose(prepared.returns['SPX'], np.log([1.1, 1.1, 1, 1.1]))
        np.testing.assert_allclose(prepared.returns['GLD'], np.log([1.1, 1.1, 80 / 55, 1.1]))

    def test_returns_use_prior_session_before_period_slicing(self):
        write_prices(self.path, [
            ('2019-12-31', 100, 50), ('2020-01-02', 105, 55), ('2020-01-03', 110, 58),
        ])

        pandemic = prepare_data(self.path).samples['Pandemic']

        self.assertEqual(pandemic.index.strftime('%Y-%m-%d').tolist(), ['2020-01-02', '2020-01-03'])
        np.testing.assert_allclose(pandemic.iloc[0][['SPX', 'GLD']], np.log([1.05, 1.1]))

    def test_rejects_invalid_dates_and_prices(self):
        for when, price in [
            ('2019-05-24', 100),   # duplicate date
            ('not-a-date', 100),
            ('2019-05-27', 100),   # exchange holiday
            ('2019-05-28', 0),
            ('2019-05-28', -50),
            ('2019-05-28', ''),
            ('2019-05-28', 'inf'),
        ]:
            with self.subTest(when=when, price=price):
                write_prices(self.path, [('2019-05-24', 90, 40), (when, price, 44)])
                with self.assertRaises(ValueError):
                    prepare_data(self.path)

    def test_rejects_unexpected_schema(self):
        self.path.write_text('DATE,SPX,GLD\n2019-05-24,100,40\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            prepare_data(self.path)


class EstimatorTests(unittest.TestCase):
    def test_baseline_te_history_stays_inside_each_block(self):
        sample = pd.DataFrame({
            'SPX': [10, 11, 12, 20, 21],
            'GLD': [100, 101, 102, 200, 201],
            'segment': [1, 1, 1, 2, 2],
        })

        x_history, y_present, y_history, block_sizes = te_tuples(sample, 'SPX', 'GLD')

        self.assertEqual(list(block_sizes), [2, 1])
        np.testing.assert_array_equal(x_history, [[10], [11], [20]])
        np.testing.assert_array_equal(y_present, [[101], [102], [201]])
        np.testing.assert_array_equal(y_history, [[100], [101], [200]])

    def test_te_embedding_applies_source_delay_and_both_history_spacings(self):
        sample = pd.DataFrame({
            'SPX': np.arange(10, 17),
            'GLD': np.arange(100, 107),
            'segment': 1,
        })

        x_history, y_present, y_history, block_sizes = te_tuples(
            sample, 'SPX', 'GLD', delay=2, embed=(2, 2, 2, 1),
        )

        self.assertEqual(list(block_sizes), [4])
        np.testing.assert_array_equal(x_history, [[11, 10], [12, 11], [13, 12], [14, 13]])
        np.testing.assert_array_equal(y_present, [[103], [104], [105], [106]])
        np.testing.assert_array_equal(y_history, [[102, 100], [103, 101], [104, 102], [105, 103]])

    def test_permutation_count_and_seed(self):
        count = 9
        first = surrogate_orders([6, 7], 42, 'permutation', 1, count)
        repeat = surrogate_orders([6, 7], 42, 'permutation', 1, count)
        different = surrogate_orders([6, 7], 43, 'permutation', 1, count)

        self.assertEqual(first.shape, (count, 13))
        np.testing.assert_array_equal(first, repeat)
        self.assertFalse(np.array_equal(first, different))
        np.testing.assert_array_equal(np.sort(first, axis=1), np.tile(np.arange(13), (count, 1)))

    def test_circular_shift_preserves_order_within_each_block(self):
        blocks = [19, 23]
        window = 8
        orders = surrogate_orders(blocks, 42, 'circular_shift', window, 6)
        self.assertEqual(orders.shape, (6, sum(blocks)))
        offset = 0
        for size in blocks:
            base = np.arange(size)
            allowed = range(window + 1, size - window)
            for order in orders:
                shifted = order[offset:offset + size] - offset
                self.assertTrue(any(np.array_equal(shifted, np.roll(base, k)) for k in allowed))
            offset += size

    def test_empirical_p_value_includes_ties_and_never_returns_zero(self):
        p_value, count = permutation_p_value(2.0, np.array([1.0, 2.0, 3.0, 0.0]))
        self.assertEqual((p_value, count), (0.6, 2))
        self.assertEqual(permutation_p_value(4.0, np.array([1.0, 2.0, 3.0])), (0.25, 0))

    def test_holm_adjusts_in_original_order_and_clips_at_one(self):
        adjusted = holm_adjust([0.03, 0.01, 0.04, 0.03, 0.99])
        np.testing.assert_allclose(adjusted, [0.12, 0.05, 0.12, 0.12, 0.99])
        np.testing.assert_allclose(holm_adjust([0.4, 0.8, 0.7]), [1.0, 1.0, 1.0])


@unittest.skipUnless(JIDT_JAR, 'Set JIDT_JAR to run the Java integration tests')
class JavaIntegrationTests(unittest.TestCase):
    def test_jidt_estimates_mi_and_te_from_synthetic_signals(self):
        rng = np.random.default_rng(29)
        spx = rng.normal(size=100)
        gld = np.roll(spx, 1) + rng.normal(size=100)
        sample = pd.DataFrame({'SPX': spx, 'GLD': gld, 'segment': np.repeat([1, 2], [60, 40])})
        engine = Jidt(Path(JIDT_JAR))

        for measure, sizes in [('MI', [60, 40]), ('TE', [59, 39])]:
            with self.subTest(measure=measure):
                calculator, observed, blocks, _ = engine.estimate(sample, measure=measure)
                self.assertTrue(np.isfinite(observed))
                self.assertEqual(list(blocks), sizes)
                self.assertEqual(int(calculator.getNumObservations()), sum(sizes))

    def test_jidt_significance_reorders_mi_second_variable_and_te_source_history(self):
        rng = np.random.default_rng(18)
        sample = pd.DataFrame({'SPX': rng.normal(size=60), 'GLD': rng.normal(size=60), 'segment': 1})
        engine = Jidt(Path(JIDT_JAR))
        for measure in ['MI', 'TE']:
            with self.subTest(measure=measure):
                calculator, _, blocks, _ = engine.estimate(sample, measure=measure, window=2)
                orders = surrogate_orders(blocks, 18, 'permutation', 2, 4)
                values, _ = engine.significance(calculator, measure, orders)
                if measure == 'MI':
                    expected = [
                        engine.estimate(sample.assign(GLD=sample['GLD'].to_numpy()[order]),
                                        measure='MI', window=2)[1]
                        for order in orders
                    ]
                else:
                    java_order = jpype.JArray(jpype.JInt)
                    expected = [
                        float(calculator.computeAverageLocalOfObservations(1, java_order(order.tolist())))
                        for order in orders
                    ]
                np.testing.assert_allclose(values, expected, rtol=0, atol=1e-10)

    def test_cli_writes_synthetic_smoke_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prices_file = root / 'synthetic_prices.csv'
            output = root / 'results'
            calendar = xc.get_calendar('XNYS', start='2017-12-01', end='2020-12-31')
            dates = calendar.sessions_in_range('2018-01-01', '2018-06-30').append(
                calendar.sessions_in_range('2020-01-01', '2020-06-30'),
            )
            rng = np.random.default_rng(42)
            prices = np.exp(rng.normal(0, 0.01, (len(dates), 2)).cumsum(axis=0)) * [100, 50]
            write_prices(prices_file, [(stamp.date(), *row) for stamp, row in zip(dates, prices)])
            command = [
                sys.executable, '-m', 'analysis', '--data', str(prices_file),
                '--jar', str(Path(JIDT_JAR).resolve()), '--output', str(output), '--permutations', '4',
            ]
            completed = subprocess.run(
                command, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                timeout=60, env={
                    **os.environ, 'MPLBACKEND': 'Agg',
                    'MPLCONFIGDIR': str(root / 'mpl'), 'XDG_CACHE_HOME': str(root / 'cache'),
                },
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            results = pd.read_csv(output / 'primary_results.csv')
            surrogates = pd.read_csv(output / 'surrogate_distributions.csv')
            self.assertEqual(len(results), 6)
            self.assertEqual(results['measure'].value_counts().to_dict(), {'TE': 4, 'MI': 2})
            keys = ['period', 'measure', 'source', 'target']
            self.assertEqual(len(results[keys].drop_duplicates()), 6)
            self.assertEqual(set(surrogates['method']), {'permutation', 'circular_shift'})
            self.assertEqual(len(surrogates), 48)
            groups = surrogates.groupby([*keys, 'method'])
            self.assertTrue(groups.size().eq(4).all())
            for test in results.to_dict('records'):
                test_key = tuple(test[key] for key in keys)
                for method in ['permutation', 'circular_shift']:
                    null = groups.get_group((*test_key, method))['estimate_nats']
                    exceedances = int((null >= test['estimate_nats']).sum())
                    self.assertEqual(test[f'{method}_exceedances'], exceedances)
                    self.assertAlmostEqual(test[f'{method}_p_mc'], (exceedances + 1) / 5)
            np.testing.assert_allclose(
                results['p_holm_primary'], holm_adjust(results['permutation_p_mc']),
            )
            with (output / 'analysis_settings.json').open(encoding='utf-8') as handle:
                settings = json.load(handle)
            self.assertEqual(settings['run_type'], 'smoke')
            self.assertEqual(settings['surrogates'], 4)


if __name__ == '__main__':
    unittest.main()
