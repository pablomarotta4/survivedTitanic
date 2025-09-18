# Modelo Funcional de Predicción del Titanic con PyTorch

## 🎯 Resumen del Proyecto

Se ha creado exitosamente un modelo básico y funcional de PyTorch para predecir la supervivencia en el Titanic, basado en los datos procesados con feature engineering.

## ✅ Lo que se ha completado:

### 1. **Modelo de Red Neuronal Implementado**
- **Arquitectura**: 15 → 64 → 32 → 16 → 1 neuronas
- **Activaciones**: ReLU + Dropout (30%) para regularización
- **Salida**: Sigmoid para probabilidades binarias
- **Optimizador**: Adam con early stopping
- **Función de pérdida**: Binary Cross Entropy

### 2. **Datos Procesados Utilizados**
- **Fuente**: `data/processed/titanic_feature_engineered.csv`
- **Características**: 15 variables procesadas y normalizadas
- **Muestras**: 891 pasajeros
- **Distribución**: 61.6% no sobrevivieron, 38.4% sobrevivieron

### 3. **Rendimiento del Modelo**
- **Accuracy**: 81.0%
- **Precision**: 78.7%
- **Recall**: 69.6%
- **F1-Score**: 73.8%
- **AUC-ROC**: 86.3%

### 4. **Archivos Creados**

#### Scripts Principales:
- `src/titanic_model.py` - Modelo completo con todas las funcionalidades
- `src/final_model.py` - Versión optimizada y lista para producción
- `src/simple_test.py` - Test funcional básico
- `src/demo_model.py` - Script de demostración

#### Notebook:
- `notebooks/04_pytorch_model_demo.ipynb` - Demostración interactiva completa

#### Modelos Guardados:
- `models/titanic_final_model.pth` - Modelo entrenado final
- `models/test_model.pth` - Modelo de prueba

## 🔧 Características Técnicas

### Arquitectura de la Red:
```
Entrada (15 características)
    ↓
Capa Oculta 1: 64 neuronas + ReLU + Dropout(0.3)
    ↓
Capa Oculta 2: 32 neuronas + ReLU + Dropout(0.3)
    ↓
Capa Oculta 3: 16 neuronas + ReLU
    ↓
Salida: 1 neurona + Sigmoid
```

### Características Utilizadas:
1. Pclass (Clase del pasajero)
2. Sex_Encoded (Sexo codificado)
3. Title_Encoded (Título extraído del nombre)
4. Embarked_C (Puerto Cherbourg)
5. Embarked_Q (Puerto Queenstown)
6. Embarked_S (Puerto Southampton)
7. Has_Cabin (Tiene cabina)
8. Cabin_B (Cabina B)
9. Cabin_C (Cabina C)
10. Cabin_D (Cabina D)
11. Cabin_E (Cabina E)
12. Age_std (Edad normalizada)
13. SibSp_std (Hermanos/cónyuge normalizado)
14. Parch_robust (Padres/hijos robusto)
15. Fare_robust (Tarifa robusta)

## 🎭 Predicciones de Ejemplo

### Casos de Alta Probabilidad de Supervivencia:
- **Mujer joven, Primera clase**: 97.9% probabilidad
- **Mujer con cabina, Puerto Cherbourg**: ~85% probabilidad

### Casos de Baja Probabilidad de Supervivencia:
- **Hombre adulto, Tercera clase**: 7.7% probabilidad
- **Hombre sin cabina, Puerto Southampton**: ~15% probabilidad

## 💡 Factores Más Importantes

1. **Sexo**: Ser mujer aumenta significativamente las posibilidades
2. **Clase social**: Primera clase tiene mejor tasa de supervivencia
3. **Cabina**: Tener cabina indica mayor probabilidad de supervivencia
4. **Puerto de embarque**: Cherbourg es más favorable
5. **Tarifa**: Tarifas altas correlacionan con supervivencia
6. **Título**: Miss/Mrs tienen mejor supervivencia que Mr

## 🚀 Cómo Usar el Modelo

### Opción 1: Script Simple
```bash
cd src
python simple_test.py
```

### Opción 2: Modelo Completo
```bash
cd src
python final_model.py
```

### Opción 3: Notebook Interactivo
```bash
jupyter notebook notebooks/04_pytorch_model_demo.ipynb
```

## 📊 Resultados del Test Funcional

✅ **Todos los tests pasaron exitosamente:**
- Carga de datos procesados
- Preparación y normalización de características
- Entrenamiento del modelo con early stopping
- Evaluación con métricas completas
- Predicciones sobre casos reales y ficticios
- Guardado y carga del modelo

## 🎉 Conclusión

El modelo está **completamente funcional** y listo para:
- Hacer predicciones sobre nuevos pasajeros
- Integración en aplicaciones web/móviles
- Análisis de factores de supervivencia
- Demostración educativa de Machine Learning

**El modelo básico y funcional de PyTorch para predicción de supervivencia del Titanic ha sido implementado exitosamente y está listo para usar.**
