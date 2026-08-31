# Arquitectura del Sistema de Machine Learning
**Proyecto**: Telecom Demand Prediction  
**Estilo**: Pipeline Modular Orientado a Objetos (SOLID)  

---

## Diagrama de Flujo del Pipeline (Mermaid)

```mermaid
flowchart TD
    A[Client.csv & Record.csv] --> B[DataLoader: Merge por Customer_ID]
    B --> C[DataPreprocessor: Deduplicación & Imputación]
    C --> D[FeatureEngineer: Ratios & Agregación Espacial por Área]
    D --> E[TelecomDemandPredictor: Split 80/20 & Regresión]
    E --> F[Evaluación R2, MAE, RMSE]
    E --> G[Matriz Ejecutiva de Acciones por Zona]
```

## Componentes y Responsabilidades
1. **DataLoader**: Carga, validación de integridad y cruce relacional.
2. **DataPreprocessor**: Saneamiento de valores atípicos y faltantes.
3. **FeatureEngineer**: Extracción de conocimiento y agregaciones espaciales.
4. **TelecomDemandPredictor**: Algoritmos de Scikit-Learn y reglas de decisión empresarial.
