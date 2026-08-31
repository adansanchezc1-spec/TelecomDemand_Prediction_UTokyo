"""
Módulo de Modelado Predictivo, Evaluación e Interpretabilidad.
Estándar: Scikit-Learn / Machine Learning Pipeline.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


class TelecomDemandPredictor:
    """
    Entrena modelos de regresión para anticipar la demanda de infraestructura telecom.
    """

    def __init__(self, model_type: str = 'linear', test_size: float = 0.2, random_state: int = 42):
        self.model_type = model_type
        self.test_size = test_size
        self.random_state = random_state
        self.model = LinearRegression() if model_type == 'linear' else Ridge(alpha=1.0)
        self.metrics: Dict[str, float] = {}

    def train_and_evaluate(self, area_data: pd.DataFrame) -> Tuple[Dict[str, float], pd.DataFrame]:
        """Entrena el modelo y calcula métricas de desempeño."""
        X = area_data.drop(columns=['target_customers'])
        y = area_data['target_customers']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        self.metrics = {
            'R2': float(r2_score(y_test, y_pred)),
            'MAE': float(mean_absolute_error(y_test, y_pred)),
            'MSE': float(mean_squared_error(y_test, y_pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_test, y_pred)))
        }

        full_preds = self.model.predict(X)
        results_df = pd.DataFrame({
            'Actual_Customers': y,
            'Predicted_Customers': np.round(full_preds, 1),
            'Delta': np.round(full_preds - y, 1)
        }, index=area_data.index)

        results_df['Recommended_Action'] = np.where(
            results_df['Delta'] > 100, 'Aumentar Capacidad (+15%)',
            np.where(results_df['Delta'] < -100, 'Reasignar Excedente (-10%)', 'Mantener Capacidad Actual')
        )

        return self.metrics, results_df
