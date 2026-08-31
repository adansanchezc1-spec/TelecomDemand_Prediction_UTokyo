"""
Pipeline Principal Ejecutable (CLI) para Predicción de Demanda Telecom.
CGI Global · Universidad de Tokio (Japón) & Adán Sánchez Cubillos.
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from preprocessor import DataPreprocessor
from feature_engineering import FeatureEngineer
from model import TelecomDemandPredictor


def run_pipeline(data_dir: str, output_dir: str, nrows: int = None):
    print("=================================================================")
    print("  SISTEMA PREDICTIVO DE DEMANDA TELECOM & FEATURE ENGINEERING  ")
    print("  Programa: CGI Global · Universidad de Tokio (Japón)           ")
    print("  Autor: Adán Y. Sánchez Cubillos (Univ. de La Salle)           ")
    print("=================================================================\n")

    # 1. Ingesta
    print("[1/5] Ingestando datasets relacionales (Client.csv + Record.csv)...")
    loader = DataLoader(data_dir=data_dir)
    client_df, record_df = loader.load_raw_data(nrows=nrows)
    print(f"      * Client shape: {client_df.shape}")
    print(f"      * Record shape: {record_df.shape}")

    merged_df = loader.merge_datasets(client_df, record_df)
    print(f"      * Datasets combinados: {merged_df.shape[0]} registros, {merged_df.shape[1]} columnas.")

    # 2. Preprocesamiento
    print("\n[2/5] Saneando datos e imputando valores faltantes...")
    preprocessor = DataPreprocessor(drop_customer_id=False)
    dedup_df = preprocessor.remove_duplicates(merged_df, subset_col='Customer_ID')
    clean_df = preprocessor.impute_missing_values(dedup_df)
    print(f"      * Registros saneados: {clean_df.shape[0]}")

    # 3. Feature Engineering
    print("\n[3/5] Creando variables avanzadas y agregando por área geográfica...")
    fe = FeatureEngineer()
    feat_df = fe.create_individual_features(clean_df)
    area_data = fe.aggregate_by_area(feat_df)
    print(f"      * Áreas geográficas modeladas: {area_data.shape[0]}")

    # 4. Modelado Predictivo
    print("\n[4/5] Entrenando modelo predictivo de demanda zonal...")
    predictor = TelecomDemandPredictor(model_type='linear', test_size=0.2, random_state=42)
    metrics, results_df = predictor.train_and_evaluate(area_data)

    print("\n[5/5] Métricas de Desempeño del Modelo:")
    print(f"      * R^2 Score: {metrics['R2']:.4f}")
    print(f"      * MAE:       {metrics['MAE']:.4f}")
    print(f"      * RMSE:      {metrics['RMSE']:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "telecom_demand_predictions.csv")
    results_df.to_csv(out_path)
    print(f"\n[OK] Resultados ejecutivos guardados exitosamente en: {out_path}")
    print("\nPrimeras recomendaciones por área:")
    print(results_df.head(6))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Pipeline Predictivo Telecom Demand CGI UTokyo")
    parser.add_argument('--data_dir', type=str, default='../data/raw', help="Ruta al directorio de datos raw")
    parser.add_argument('--output_dir', type=str, default='../data/processed', help="Directorio de salida")
    parser.add_argument('--nrows', type=int, default=5000, help="Número de filas a procesar (None para full)")

    args = parser.parse_args()
    run_pipeline(args.data_dir, args.output_dir, args.nrows)
