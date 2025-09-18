"""
Script de demostración del modelo de predicción del Titanic
Versión simplificada para testing funcional

Autor: Asistente IA
Fecha: 2024
"""

import sys
import os
sys.path.append('.')

from titanic_model import TitanicPredictor
import pandas as pd
import numpy as np


def quick_demo():
    """
    Demostración rápida del modelo
    """
    print("🚢 DEMOSTRACIÓN DEL MODELO DE PREDICCIÓN DEL TITANIC")
    print("=" * 60)
    
    # Crear predictor
    predictor = TitanicPredictor()
    
    # Cargar datos procesados
    print("\n📂 Cargando datos procesados...")
    try:
        X, y = predictor.load_processed_data()
        print("✅ Datos cargados exitosamente")
    except Exception as e:
        print(f"❌ Error cargando datos: {e}")
        print("Asegúrate de que el archivo '../data/processed/titanic_feature_engineered.csv' existe")
        return False
    
    # Entrenar modelo (versión rápida)
    print("\n🚀 Entrenando modelo (versión rápida - 30 épocas)...")
    try:
        X_test, y_test = predictor.train_model(X, y, epochs=30)
        print("✅ Modelo entrenado exitosamente")
    except Exception as e:
        print(f"❌ Error entrenando modelo: {e}")
        return False
    
    # Guardar modelo
    print("\n💾 Guardando modelo...")
    try:
        predictor.save_model('../models/demo_titanic_model.pth')
        print("✅ Modelo guardado exitosamente")
    except Exception as e:
        print(f"❌ Error guardando modelo: {e}")
        return False
    
    # Demostrar predicciones
    print("\n🔮 DEMOSTRACIÓN DE PREDICCIONES")
    print("-" * 40)
    
    # Tomar algunos casos reales para demostrar
    test_cases = [
        {"idx": 0, "desc": "Braund, Mr. Owen Harris (Hombre, 3ra clase)"},
        {"idx": 1, "desc": "Cumings, Mrs. John Bradley (Mujer, 1ra clase)"},
        {"idx": 2, "desc": "Heikkinen, Miss. Laina (Mujer joven, 3ra clase)"},
        {"idx": 3, "desc": "Futrelle, Mrs. Jacques Heath (Mujer, 1ra clase)"},
        {"idx": 4, "desc": "Allen, Mr. William Henry (Hombre, 3ra clase)"}
    ]
    
    correct_predictions = 0
    total_predictions = len(test_cases)
    
    for case in test_cases:
        idx = case["idx"]
        sample_X = X.iloc[idx:idx+1]
        sample_y = y.iloc[idx]
        
        # Hacer predicción
        predictions, probabilities = predictor.predict(sample_X)
        
        # Verificar si es correcta
        is_correct = predictions[0] == sample_y
        if is_correct:
            correct_predictions += 1
        
        result = "Sobrevivió" if predictions[0] == 1 else "No sobrevivió"
        real_result = "Sobrevivió" if sample_y == 1 else "No sobrevivió"
        
        print(f"\n👤 {case['desc']}:")
        print(f"   Real: {real_result}")
        print(f"   Predicción: {result}")
        print(f"   Probabilidad: {probabilities[0]:.3f}")
        print(f"   {'✅ Correcto' if is_correct else '❌ Incorrecto'}")
    
    # Resumen
    print(f"\n📊 RESUMEN DE PREDICCIONES:")
    print(f"✅ Correctas: {correct_predictions}/{total_predictions}")
    print(f"📈 Precisión: {correct_predictions/total_predictions*100:.1f}%")
    
    # Crear caso ficticio
    print(f"\n🎭 PREDICCIÓN PARA PASAJERO FICTICIO:")
    print("-" * 45)
    
    # Crear un pasajero ficticio con características favorables
    fictional_features = {
        'Pclass': 1,           # Primera clase
        'Sex_Encoded': 0,      # Mujer
        'Title_Encoded': 1,    # Miss (mujer joven)
        'Embarked_C': True,    # Cherbourg (puerto favorable)
        'Embarked_Q': False,
        'Embarked_S': False,
        'Has_Cabin': 1,        # Tiene cabina
        'Cabin_B': False,
        'Cabin_C': True,       # Cabina C (favorable)
        'Cabin_D': False,
        'Cabin_E': False,
        'Age_std': -0.5,       # Joven (edad normalizada)
        'SibSp_std': 0.0,      # Sin hermanos/cónyuge
        'Parch_robust': 0.0,   # Sin padres/hijos
        'Fare_robust': 2.0     # Tarifa alta
    }
    
    # Convertir a DataFrame
    fictional_df = pd.DataFrame([list(fictional_features.values())], 
                               columns=list(fictional_features.keys()))
    
    # Hacer predicción
    predictions, probabilities = predictor.predict(fictional_df)
    
    result = "Sobrevivió" if predictions[0] == 1 else "No sobrevivió"
    confidence = probabilities[0]
    
    print(f"👤 Pasajero ficticio:")
    print(f"   Mujer joven, Primera clase, Con cabina, Tarifa alta")
    print(f"   Resultado: {result}")
    print(f"   Confianza: {confidence:.3f} ({confidence*100:.1f}%)")
    
    if confidence > 0.7:
        print("   📈 Alta probabilidad de supervivencia")
    elif confidence < 0.3:
        print("   📉 Baja probabilidad de supervivencia")
    else:
        print("   ⚖️ Probabilidad intermedia")
    
    print(f"\n🎉 ¡DEMOSTRACIÓN COMPLETADA!")
    print("El modelo está funcionando correctamente y listo para usar.")
    
    return True


def test_model_components():
    """
    Test individual de componentes del modelo
    """
    print("\n🧪 TESTING DE COMPONENTES DEL MODELO")
    print("=" * 45)
    
    # Test 1: Creación del predictor
    print("1️⃣ Test: Creación del predictor...")
    try:
        predictor = TitanicPredictor()
        print("   ✅ Predictor creado correctamente")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 2: Carga de datos
    print("2️⃣ Test: Carga de datos...")
    try:
        X, y = predictor.load_processed_data()
        print(f"   ✅ Datos cargados: {X.shape[0]} muestras, {X.shape[1]} características")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 3: Entrenamiento rápido
    print("3️⃣ Test: Entrenamiento rápido...")
    try:
        predictor.train_model(X, y, epochs=10)
        print("   ✅ Modelo entrenado correctamente")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 4: Predicciones
    print("4️⃣ Test: Predicciones...")
    try:
        sample_X = X.head(3)
        predictions, probabilities = predictor.predict(sample_X)
        print(f"   ✅ Predicciones generadas: {len(predictions)} resultados")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 5: Guardado/carga
    print("5️⃣ Test: Guardado y carga...")
    try:
        predictor.save_model('../models/test_components.pth')
        
        new_predictor = TitanicPredictor()
        new_predictor.load_model('../models/test_components.pth')
        
        # Verificar que funciona igual
        new_predictions, _ = new_predictor.predict(sample_X)
        if np.array_equal(predictions, new_predictions):
            print("   ✅ Guardado y carga funcionando correctamente")
        else:
            print("   ❌ Error: predicciones diferentes después de cargar")
            return False
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("\n✅ TODOS LOS TESTS DE COMPONENTES PASARON")
    return True


if __name__ == "__main__":
    print("🚀 INICIANDO DEMOSTRACIÓN DEL MODELO")
    print("=" * 50)
    
    # Primero ejecutar tests de componentes
    if test_model_components():
        print("\n" + "="*50)
        # Si los tests pasan, ejecutar demostración completa
        quick_demo()
    else:
        print("\n❌ Los tests de componentes fallaron. Revisa los errores.")
