"""
Test simple y funcional del modelo de predicción del Titanic
Versión minimalista para verificar funcionalidad básica
"""

import sys
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class SimpleTitanicNet(nn.Module):
    """Red neuronal simple para el Titanic"""
    
    def __init__(self, input_size=15):
        super(SimpleTitanicNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x


def test_basic_functionality():
    """Test básico de funcionalidad"""
    print("🧪 TEST BÁSICO DE FUNCIONALIDAD")
    print("=" * 40)
    
    # Test 1: Cargar datos
    print("1️⃣ Cargando datos...")
    try:
        data_path = '../data/processed/titanic_feature_engineered.csv'
        df = pd.read_csv(data_path)
        print(f"   ✅ Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 2: Preparar datos
    print("2️⃣ Preparando datos...")
    try:
        feature_cols = [col for col in df.columns if col not in ['PassengerId', 'Survived']]
        X = df[feature_cols]
        y = df['Survived']
        
        # Convertir columnas booleanas de string a bool
        bool_cols = ['Embarked_C', 'Embarked_Q', 'Embarked_S', 'Has_Cabin', 'Cabin_B', 'Cabin_C', 'Cabin_D', 'Cabin_E']
        for col in bool_cols:
            if col in X.columns:
                X[col] = X[col].map({'True': True, 'False': False, True: True, False: False})
        
        # Asegurar que todos los datos sean numéricos
        X = X.astype(np.float32)
        y = y.astype(np.float32)
        
        print(f"   ✅ Características: {X.shape[1]}, Objetivo: {y.shape[0]}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 3: División train/test
    print("3️⃣ Dividiendo datos...")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"   ✅ Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 4: Crear modelo
    print("4️⃣ Creando modelo...")
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = SimpleTitanicNet(X_train.shape[1]).to(device)
        print(f"   ✅ Modelo creado en dispositivo: {device}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 5: Entrenamiento rápido
    print("5️⃣ Entrenando modelo (5 épocas)...")
    try:
        # Convertir a tensores
        X_train_tensor = torch.FloatTensor(X_train.values).to(device)
        X_test_tensor = torch.FloatTensor(X_test.values).to(device)
        y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1).to(device)
        y_test_tensor = torch.FloatTensor(y_test.values).reshape(-1, 1).to(device)
        
        # Configurar entrenamiento
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Entrenar
        model.train()
        for epoch in range(5):
            optimizer.zero_grad()
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()
        
        print(f"   ✅ Entrenamiento completado, pérdida final: {loss.item():.4f}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 6: Predicciones
    print("6️⃣ Probando predicciones...")
    try:
        model.eval()
        with torch.no_grad():
            y_pred_proba = model(X_test_tensor).cpu().numpy().flatten()
            y_pred = (y_pred_proba > 0.5).astype(int)
            y_true = y_test_tensor.cpu().numpy().flatten()
        
        accuracy = accuracy_score(y_true, y_pred)
        print(f"   ✅ Predicciones generadas, accuracy: {accuracy:.3f}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 7: Métricas
    print("7️⃣ Calculando métricas...")
    try:
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        print(f"   ✅ Métricas calculadas:")
        print(f"      Accuracy: {accuracy:.3f}")
        print(f"      Precision: {precision:.3f}")
        print(f"      Recall: {recall:.3f}")
        print(f"      F1-Score: {f1:.3f}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("\n🎉 ¡TODOS LOS TESTS PASARON!")
    print("El modelo está funcionando correctamente.")
    
    return True


def demo_predictions():
    """Demostración de predicciones"""
    print("\n🔮 DEMOSTRACIÓN DE PREDICCIONES")
    print("=" * 40)
    
    # Cargar datos
    df = pd.read_csv('../data/processed/titanic_feature_engineered.csv')
    feature_cols = [col for col in df.columns if col not in ['PassengerId', 'Survived']]
    X = df[feature_cols]
    y = df['Survived']
    
    # Convertir columnas booleanas de string a bool
    bool_cols = ['Embarked_C', 'Embarked_Q', 'Embarked_S', 'Has_Cabin', 'Cabin_B', 'Cabin_C', 'Cabin_D', 'Cabin_E']
    for col in bool_cols:
        if col in X.columns:
            X[col] = X[col].map({'True': True, 'False': False, True: True, False: False})
    
    # Asegurar que todos los datos sean numéricos
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    
    # Crear y entrenar modelo
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleTitanicNet(X.shape[1]).to(device)
    
    X_tensor = torch.FloatTensor(X.values).to(device)
    y_tensor = torch.FloatTensor(y.values).reshape(-1, 1).to(device)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Entrenamiento rápido
    model.train()
    for epoch in range(20):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()
    
    # Hacer predicciones en algunos casos
    model.eval()
    with torch.no_grad():
        predictions = model(X_tensor[:10]).cpu().numpy().flatten()
    
    print("📋 Predicciones para los primeros 10 pasajeros:")
    print("-" * 50)
    
    correct = 0
    for i in range(10):
        real = y.iloc[i]
        pred = 1 if predictions[i] > 0.5 else 0
        prob = predictions[i]
        
        if pred == real:
            correct += 1
            status = "✅"
        else:
            status = "❌"
        
        print(f"Pasajero {i+1}: Real={real}, Pred={pred}, Prob={prob:.3f} {status}")
    
    print(f"\n📊 Precisión en muestra: {correct}/10 ({correct*10}%)")
    
    # Crear caso ficticio
    print(f"\n🎭 CASO FICTICIO:")
    print("-" * 20)
    
    # Crear características para una mujer joven de primera clase
    fictional_features = np.array([[
        1,      # Pclass: Primera clase
        0,      # Sex_Encoded: Mujer
        1,      # Title_Encoded: Miss
        1,      # Embarked_C: Cherbourg
        0,      # Embarked_Q: No
        0,      # Embarked_S: No
        1,      # Has_Cabin: Sí
        0,      # Cabin_B: No
        1,      # Cabin_C: Sí
        0,      # Cabin_D: No
        0,      # Cabin_E: No
        -0.5,   # Age_std: Joven
        0.0,    # SibSp_std: Sin hermanos
        0.0,    # Parch_robust: Sin padres/hijos
        2.0     # Fare_robust: Tarifa alta
    ]])
    
    fictional_tensor = torch.FloatTensor(fictional_features).to(device)
    
    with torch.no_grad():
        fictional_prob = model(fictional_tensor).cpu().numpy().flatten()[0]
    
    result = "Sobrevivió" if fictional_prob > 0.5 else "No sobrevivió"
    
    print(f"👤 Mujer joven, Primera clase, Con cabina, Tarifa alta")
    print(f"🔮 Predicción: {result}")
    print(f"📊 Probabilidad: {fictional_prob:.3f} ({fictional_prob*100:.1f}%)")
    
    if fictional_prob > 0.7:
        print("📈 Alta probabilidad de supervivencia")
    elif fictional_prob < 0.3:
        print("📉 Baja probabilidad de supervivencia")
    else:
        print("⚖️ Probabilidad intermedia")


if __name__ == "__main__":
    print("🚢 TEST FUNCIONAL DEL MODELO DE PREDICCIÓN DEL TITANIC")
    print("=" * 60)
    
    if test_basic_functionality():
        demo_predictions()
    else:
        print("\n❌ Los tests básicos fallaron. Revisa los errores.")
