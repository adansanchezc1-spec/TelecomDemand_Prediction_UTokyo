# Especificación de Requerimientos del Sistema (IEEE 830)
**Proyecto**: Sistema Predictivo de Demanda Telecom & Feature Engineering  
**Programa**: CGI Global · Universidad de Tokio (Japón)  
**Autor**: Adán Y. Sánchez Cubillos  
**Fecha**: 2026-08-31  

---

## 1. Requerimientos Funcionales
- **RF-001 (Ingesta Multi-fuente)**: Carga y unión relacional de datasets `Client.csv` y `Record.csv` por `Customer_ID`.
- **RF-002 (Saneamiento e Imputación)**: Detección de duplicados e imputación robusta de nulos numéricos (mediana) y categóricos (moda).
- **RF-003 (Feature Engineering Espacial)**: Creación de ratios de eficiencia de llamadas, ingresos unitarios y agregación zonal por `area`.
- **RF-004 (Modelado Predictivo)**: Entrenamiento de modelos de regresión supervisada para anticipar el número de clientes por zona geográfica.
- **RF-005 (Matriz de Recomendación)**: Generación de directrices ejecutivas de asignación y dimensionamiento de infraestructura.

## 2. Requerimientos No Funcionales
- **RNF-001 (Modularidad)**: Arquitectura orientada a objetos bajo principios SOLID y estándares PEP 8.
- **RNF-002 (Mantenibilidad & Tests)**: Cobertura de pruebas unitarias con Pytest.
- **RNF-003 (Trazabilidad & Reproducibilidad)**: Seeds fijos de partición y reportes estructurados CSV.
