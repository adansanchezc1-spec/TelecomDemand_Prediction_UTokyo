"""
Módulo de Feature Engineering y Agregación Espacial por Área.
Estándar: CRISP-DM / Feature Engineering Avanzado.
"""
import pandas as pd
import numpy as np
from typing import Tuple


class FeatureEngineer:
    """
    Genera características avanzadas (ratios de uso, consumo medio) y agregaciones zonales.
    """

    def create_individual_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Crea ratios e indicadores de consumo individual."""
        df_feat = df.copy()

        if 'complete_Mean' in df_feat.columns and 'attempt_Mean' in df_feat.columns:
            df_feat['completion_rate'] = np.where(
                df_feat['attempt_Mean'] > 0,
                df_feat['complete_Mean'] / df_feat['attempt_Mean'],
                0.0
            )

        if 'totrev' in df_feat.columns and 'totmou' in df_feat.columns:
            df_feat['rev_per_mou'] = np.where(
                df_feat['totmou'] > 0,
                df_feat['totrev'] / df_feat['totmou'],
                0.0
            )

        if 'mou_peav_Mean' in df_feat.columns and 'mou_Mean' in df_feat.columns:
            df_feat['peak_ratio'] = np.where(
                df_feat['mou_Mean'] > 0,
                df_feat['mou_peav_Mean'] / df_feat['mou_Mean'],
                0.0
            )

        return df_feat

    def aggregate_by_area(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Agrupa los datos por zona geográfica ('area') y calcula el conteo de clientes
        junto con las características promedio zonales.
        """
        if 'area' not in df.columns:
            raise KeyError("La columna 'area' es requerida para la agregación espacial.")

        area_demand = df['area'].value_counts()
        num_cols = df.select_dtypes(include=[np.number]).columns
        area_features = df.groupby('area')[num_cols].mean()
        area_features['target_customers'] = area_demand

        return area_features
