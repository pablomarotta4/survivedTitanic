# Titanic Survival Prediction - Proyecto de Aprendizaje

Proyecto de Machine Learning para predecir la supervivencia de pasajeros en el hundimiento del Titanic.

## Estructura del Proyecto

```
survivedTitanic/
├── data/                   # Datos del proyecto
│   ├── raw/               # Datos originales (train.csv, test.csv)
│   └── processed/         # Datos procesados
├── notebooks/             # Jupyter notebooks
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
├── src/                   # Código fuente
│   ├── data/             # Scripts de procesamiento de datos
│   ├── features/         # Ingeniería de características
│   ├── models/           # Modelos de ML
│   └── visualization/    # Visualizaciones
├── models/               # Modelos entrenados guardados
├── reports/              # Reportes y visualizaciones
├── tests/                # Tests unitarios
└── requirements.txt      # Dependencias
```

## Instalación

1. Crear entorno virtual:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # En Windows
   ```

2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## Uso

1. Colocar los archivos `train.csv` y `test.csv` en `data/raw/`
2. Ejecutar los notebooks en orden:
   - `01_exploratory_analysis.ipynb`
   - `02_feature_engineering.ipynb`
   - `03_model_training.ipynb`

## Objetivo

Predecir si un pasajero del Titanic sobrevivió o no basándose en características como:
- Clase del pasajero
- Sexo
- Edad
- Tarifa pagada
- Puerto de embarque
- Tamaño de la familia
