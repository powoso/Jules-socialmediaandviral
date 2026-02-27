import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from social_prediction.analysis.growth_modeling import GrowthModeler, linear_func
from social_prediction.data_collection.social_blade import MockSocialBladeCollector

class TestGrowthModeling(unittest.TestCase):

    def setUp(self):
        self.modeler = GrowthModeler()
        self.collector = MockSocialBladeCollector()

    def test_mock_data_generation(self):
        """Test that mock data is generated with correct structure."""
        df = self.collector.get_historical_data("test_user", days=10, growth_type="linear")
        self.assertIsInstance(df, pd.DataFrame)
        self.assertListEqual(list(df.columns), ['date', 'followers', 'views'])
        self.assertEqual(len(df), 11) # 10 days ago to today inclusive = 11 points?
        # range(start, end) includes start but maybe not end if freq='D'?
        # let's check len
        # In code: dates = pd.date_range(start=start_date, end=end_date, freq='D')
        # start = now - 10 days. end = now.
        # This usually produces 11 days (0, 1, ..., 10).
        self.assertTrue(len(df) >= 10)
        self.assertTrue(df['followers'].is_monotonic_increasing)

    def test_linear_fitting(self):
        """Test that linear data is correctly identified as linear."""
        # Create perfect linear data
        dates = pd.date_range(start='2023-01-01', periods=50, freq='D')
        followers = np.arange(50) * 100 + 1000
        df = pd.DataFrame({'date': dates, 'followers': followers})

        best_model = self.modeler.fit_best_model(df)
        self.assertEqual(best_model, 'linear')

        # Test prediction
        # target = current + 100*10 (10 days later)
        target = followers[-1] + 1000
        pred_date = self.modeler.predict_target_date(target)

        expected_date = dates[-1] + timedelta(days=10)
        # Allow 1 day margin of error due to integer rounding/optimization
        diff = abs((pred_date - expected_date).days)
        self.assertTrue(diff <= 1)

    def test_exponential_fitting(self):
        """Test that exponential data is correctly identified."""
        dates = pd.date_range(start='2023-01-01', periods=50, freq='D')
        # y = 1000 * e^(0.05*t)
        t = np.arange(50)
        followers = 1000 * np.exp(0.05 * t)
        df = pd.DataFrame({'date': dates, 'followers': followers})

        best_model = self.modeler.fit_best_model(df)
        self.assertEqual(best_model, 'exponential')

    def test_logistic_saturation(self):
        """Test that logistic model predicts saturation (None)."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        t = np.arange(100)
        L = 10000
        k = 0.2
        x0 = 50
        followers = L / (1 + np.exp(-k * (t - x0)))
        df = pd.DataFrame({'date': dates, 'followers': followers})

        self.modeler.fit_best_model(df)

        # Target above carrying capacity
        target = 20000
        pred_date = self.modeler.predict_target_date(target)
        self.assertIsNone(pred_date)

if __name__ == '__main__':
    unittest.main()
