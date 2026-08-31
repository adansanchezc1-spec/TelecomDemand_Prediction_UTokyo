"""
Módulo de Limpieza, Deduplicación e Imputación Estadística.
Estándar: ISO/IEC 25010 Calidad de Datos.
"""
import pandas as pd
import numpy as np
from typing import List


class DataPreprocessor:
    """
    Aplica saneamiento de datos, deduplicación e imputación de valores faltantes.
    """

    def __init__(self, drop_customer_id: bool = True):
        self.drop_customer_id = drop_customer_id

    def remove_duplicates(self, df: pd.DataFrame, subset_col: str = 'Customer_ID') -> pd.DataFrame:
        """Elimina duplicados basados en el identificador único."""
        if subset_col in df.columns:
            return df.drop_duplicates(subset=[subset_col])
        return df.drop_duplicates()

    def impute_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Imputa valores nulos en columnas numéricas utilizando la mediana robusta,
        y en columnas categóricas utilizando la moda.
        """
        df_cleaned = df.copy()

        # Imputación numérica con mediana
        num_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if df_cleaned[col].isnull().sum() > 0:
                median_val = df_cleaned[col].median()
                df_cleaned[col] = df_cleaned[col].fillna(median_val)

        # Imputación categórica con moda
        cat_cols = df_cleaned.select_dtypes(include=['object']).columns
        for col in cat_cols:
            if df_cleaned[col].isnull().sum() > 0:
                mode_val = df_cleaned[col].mode()
                if not mode_val.empty:
                    df_cleaned[col] = df_cleaned[col].fillna(mode_val[0])
                else:
                    df_cleaned[col] = df_cleaned[col].fillna('UNKNOWN')

        if self.drop_customer_id and 'Customer_ID' in df_cleaned.columns:
            df_cleaned = df_cleaned.drop(columns=['Customer_ID'])

        return df_cleaned
