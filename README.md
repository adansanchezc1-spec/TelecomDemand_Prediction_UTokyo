# 🛰️ Sistema Predictivo de Demanda Telecom & Feature Engineering
> **Proyecto de Machine Learning & Spatial Analytics**  
> *Programa CGI Global · Universidad de Tokio (Japón) & Adán Y. Sánchez Cubillos*

[![Python Version](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Modeling-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Author](https://img.shields.io/badge/Author-Adán%20Sánchez%20Cubillos-06B6D4)](https://github.com/adansanchezc1-spec)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 📌 Contexto & Objetivos

Desarrollo de un sistema predictivo de **Machine Learning** y **Feature Engineering Espacial** diseñado para anticipar la demanda de clientes por zona geográfica y optimizar el dimensionamiento de infraestructura de telecomunicaciones.

Desarrollado como proyecto final para el programa **CGI Global de la Universidad de Tokio (Japón)**.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               PIPELINE DE MACHINE LEARNING                             │
├───────────────────┬───────────────────┬───────────────────┬────────────────────────────┤
│ 1. INGESTA        │ 2. SANEAMIENTO    │ 3. FEATURE ENG.   │ 4. MODELADO & ACCIÓN       │
│ Client + Record   │ Deduplicación     │ Ratios de Uso &   │ Scikit-Learn Regressor     │
│ 50+ Variables     │ Imputación Mediana│ Agregación Zonal  │ Matriz de Capacidad Zonal  │
└───────────────────┴───────────────────┴───────────────────┴────────────────────────────┘
```

---

## 🚀 Características Principales

- **Integración Relacional**: Cruce e indexación de fuentes heterogéneas (`Client.csv` y `Record.csv`) vinculadas por `Customer_ID`.
- **Preprocesamiento Estadístico**: Saneamiento de duplicados e imputación no paramétrica mediante medianas robustas.
- **Feature Engineering Espacial**: Creación de tasas de completitud de llamadas (`completion_rate`), ingresos por minuto (`rev_per_mou`), ratios de horario pico (`peak_ratio`) y agregación multivariada por `area`.
- **Modelado Predictivo**: Algoritmos de regresión supervisada con evaluación rigurosa ($R^2$, MAE, MSE, RMSE).
- **Prescripción Estratégica**: Generación automatizada de decisiones ejecutivas (Aumento de Capacidad, Reasignación de Excedentes o Mantenimiento).

---

## 📁 Estructura del Repositorio

```
TelecomDemand_Prediction_UTokyo/
├── data/
│   ├── raw/                       # Datasets originales (Client.csv, Record.csv)
│   └── processed/                 # Salidas procesadas y predicciones por área
├── notebooks/
│   └── 01_telecom_demand_prediction_cgi_utokyo.ipynb
├── src/
│   ├── data_loader.py             # Ingesta y cruce relacional
│   ├── preprocessor.py            # Deduplicación e imputación estadística
│   ├── feature_engineering.py     # Ratios y agregación espacial
│   ├── model.py                   # Modelos de regresión y métricas
│   └── main.py                    # Pipeline ejecutable CLI
├── tests/
│   └── test_pipeline.py           # Suite de pruebas unitarias con Pytest
├── docs/                          # Documentación formal (IEEE 830, Arquitectura)
├── requirements.txt               # Dependencias del proyecto
├── metadata.json                  # Trazabilidad PDCO
└── README.md                      # Documentación del proyecto
```

---

## ⚙️ Instalación y Uso

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/adansanchezc1-spec/TelecomDemand_Prediction_UTokyo.git
   cd TelecomDemand_Prediction_UTokyo
   ```

2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Ejecutar el pipeline de punta a punta:
   ```bash
   python src/main.py --data_dir data/raw --output_dir data/processed --nrows 5000
   ```

4. Ejecutar pruebas unitarias:
   ```bash
   pytest tests/
   ```

---

## 👤 Autor

- **Adán Y. Sánchez Cubillos**  
  *Estudiante de Ingeniería & Programador Junior Certificado (Universidad de La Salle)*  
  *Email*: [adansanchez@hotmail.com](mailto:adansanchez@hotmail.com)  
  *GitHub*: [adansanchezc1-spec](https://github.com/adansanchezc1-spec)  
  *LinkedIn*: [adan-sanchez](https://www.linkedin.com/in/adan-sanchez-ba1931398/)
