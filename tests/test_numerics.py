"""Offline mathematical checks; no exchange downloads or historical-result claims."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

RESEARCH=Path(__file__).resolve().parents[1]/'research'


def load(name):
    spec=importlib.util.spec_from_file_location(name,RESEARCH/(name+'.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot=load('lee_pilot')
base=load('lee_baselines')
counts=load('lee_counts')
timing=load('lee_timing')
late=load('lee_late_rv')
review=load('lee_baseline_review')


class NumericalChecks(unittest.TestCase):
    def test_millisecond_and_microsecond_timestamps(self):
        stamps=pilot.timestamps(pd.Series([1704067200000,1735689600000000]))
        self.assertEqual(str(stamps.iloc[0]),'2024-01-01 00:00:00+00:00')
        self.assertEqual(str(stamps.iloc[1]),'2025-01-01 00:00:00+00:00')

    def test_known_daily_rv_and_incomplete_day_exclusion(self):
        close=100*np.exp(np.cumsum(np.full(288,.001)))
        frame=pd.DataFrame({'timestamp':pd.date_range('2024-01-01',periods=288,freq='5min',tz='UTC'),
                            'open':np.r_[100,close[:-1]],'close':close,'volume':1.,'quote_volume':10.})
        full=pilot.aggregate_btc(frame)
        partial=pilot.aggregate_btc(frame.drop(index=40))
        self.assertAlmostEqual(float(full.rv_5m.iloc[0]),288e-6,places=12)
        self.assertTrue(pd.isna(partial.rv_5m.iloc[0]))
        self.assertEqual(float(partial.close.iloc[0]),float(full.close.iloc[0]))

    def test_missing_day_breaks_calendar_window(self):
        rv=pd.Series(1.,index=pd.date_range('2024-01-01',periods=40))
        rv.iloc[10]=np.nan
        f=base.features(rv)
        self.assertTrue(pd.isna(f.week7.iloc[17]))
        self.assertEqual(float(f.week7.iloc[18]),1.)

    def test_ewma_holds_state_on_missing_rv(self):
        rv=pd.Series([1.,2.,np.nan,4.,8.])
        np.testing.assert_allclose(base.ewma(rv,.5),[np.nan,1.,1.5,1.5,2.75],equal_nan=True)

    def test_qlike_zero_and_scale_invariance(self):
        y=np.array([.001,.02,1.])
        np.testing.assert_allclose(base.qlike(y,y),0.)
        np.testing.assert_allclose(base.qlike(y,y*2),base.qlike(y*100,y*200))

    def test_baseline_internal_checks(self):
        self.assertTrue(all(v=='PASS' for v in base.self_checks().values()))

    def test_past_only_event_threshold_and_features(self):
        self.assertTrue(all(v=='PASS' for v in counts.numerical_checks().values()))

    def test_timing_edge_cases_and_lags(self):
        self.assertTrue(all(v=='PASS' for v in timing.checks().values()))

    def test_pairs_do_not_wrap_across_midnight(self):
        self.assertAlmostEqual(timing.slot_features([0,287])[1],-timing.UNIFORM_PAIR_PROB)

    def test_hourly_rv_and_late_feature_lag(self):
        self.assertTrue(all(v=='PASS' for v in late.checks().values()))

    def test_constant_paired_bootstrap(self):
        differences=np.tile([.1,-.2,0.],(73,1))
        draws=review.bootstrap_means(differences,14,100,20261115)
        np.testing.assert_allclose(draws,np.tile([.1,-.2,0.],(100,1)))


if __name__=='__main__':
    unittest.main()
