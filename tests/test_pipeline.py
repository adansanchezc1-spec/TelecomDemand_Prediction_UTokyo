"""
Pruebas Unitarias Automatizadas para el Pipeline de Telecom Demand Prediction.
Compatible con unittest y pytest.
"""
import unittest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from preprocessor import DataPreprocessor
from feature_engineering import FeatureEngineer
from model import TelecomDemandPredictor


class TestTelecomPipeline(unittest.TestCase):

    def test_preprocessor_imputation(self):
        data = {
            'Customer_ID': [1, 2, 3, 3],
            'age': [25.0, np.nan, 35.0, 35.0],
            'category': ['A', 'B', np.nan, 'B']
        }
        df = pd.DataFrame(data)
        preprocessor = DataPreprocessor(drop_customer_id=False)
        dedup = preprocessor.remove_duplicates(df, 'Customer_ID')
        self.assertEqual(len(dedup), 3)

        cleaned = preprocessor.impute_missing_values(dedup)
        self.assertEqual(cleaned['age'].isnull().sum(), 0)
        self.assertEqual(cleaned['category'].isnull().sum(), 0)

    def test_feature_engineering_aggregation(self):
        data = {
            'Customer_ID': [101, 102, 103, 104],
            'area': ['North', 'North', 'South', 'South'],
            'totrev': [100.0, 200.0, 150.0, 250.0],
            'totmou': [50.0, 100.0, 75.0, 125.0],
            'complete_Mean': [10.0, 20.0, 15.0, 25.0],
            'attempt_Mean': [12.0, 22.0, 18.0, 28.0],
            'mou_peav_Mean': [20.0, 40.0, 30.0, 50.0],
            'mou_Mean': [50.0, 100.0, 75.0, 125.0]
        }
        df = pd.DataFrame(data)
        fe = FeatureEngineer()
        feat_df = fe.create_individual_features(df)
        self.assertIn('rev_per_mou', feat_df.columns)
        self.assertEqual(feat_df['rev_per_mou'].iloc[0], 2.0)

        area_data = fe.aggregate_by_area(feat_df)
        self.assertIn('target_customers', area_data.columns)
        self.assertEqual(len(area_data), 2)
        self.assertEqual(area_data.loc['North', 'target_customers'], 2)

    def test_model_training_and_prediction(self):
        area_data = pd.DataFrame({
            'feat1': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            'feat2': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            'target_customers': [100, 200, 300, 400, 500, 600]
        }, index=['A1', 'A2', 'A3', 'A4', 'A5', 'A6'])

        predictor = TelecomDemandPredictor(model_type='linear', test_size=0.33, random_state=42)
        metrics, results_df = predictor.train_and_evaluate(area_data)

        self.assertIn('R2', metrics)
        self.assertIn('MAE', metrics)
        self.assertIn('Recommended_Action', results_df.columns)
        self.assertEqual(len(results_df), 6)


if __name__ == '__main__':
    unittest.main()
