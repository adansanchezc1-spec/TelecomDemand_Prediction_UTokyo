"""
Módulo de Carga e Integración de Datos Relacionales (Client + Record).
Estándar: DAMA-BOK / Clean Architecture.
"""
import os
import pandas as pd
from typing import Tuple, Optional


class DataLoader:
    """
    Responsable de la ingesta y unión relacional de datasets de telecomunicaciones.
    Cumple con el principio de Responsabilidad Única (SRP).
    """

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.client_path = os.path.join(data_dir, "Client.csv")
        self.record_path = os.path.join(data_dir, "Record.csv")

    def load_raw_data(self, nrows: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Carga los archivos Client.csv y Record.csv con manejo de excepciones."""
        if not os.path.exists(self.client_path):
            raise FileNotFoundError(f"No se encontró el archivo de clientes en: {self.client_path}")
        if not os.path.exists(self.record_path):
            raise FileNotFoundError(f"No se encontró el archivo de registros en: {self.record_path}")

        client_df = pd.read_csv(self.client_path, nrows=nrows)
        record_df = pd.read_csv(self.record_path, nrows=nrows)
        return client_df, record_df

    def merge_datasets(self, client_df: pd.DataFrame, record_df: pd.DataFrame) -> pd.DataFrame:
        """Combina datasets utilizando Customer_ID como clave primaria."""
        if 'Customer_ID' not in client_df.columns or 'Customer_ID' not in record_df.columns:
            raise KeyError("La columna 'Customer_ID' debe estar presente en ambos DataFrames")

        merged_df = pd.merge(client_df, record_df, on='Customer_ID', how='inner')
        return merged_df
