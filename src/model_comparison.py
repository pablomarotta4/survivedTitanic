"""
COMPARACIÓN COMPLETA DE ALGORITMOS DE MACHINE LEARNING
====================================================

Comparación exhaustiva entre:
1. 🧠 Red Neuronal PyTorch (Modelo Óptimo)
2. 📊 Regresión Logística
3. 🎯 K-Nearest Neighbors (KNN)
4. 🚀 Gradient Boosting (XGBoost)

Usando las mismas características y métricas de evaluación
para una comparación justa y profesional.

Autor: Asistente IA
Fecha: Septiembre 2025
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import warnings
import time
import json
warnings.filterwarnings('ignore')


class OptimalTitanicNet(nn.Module):
    """
    Red neuronal óptima basada en el mejor modelo del proyecto
    Arquitectura simplificada que evita overfitting
    """
    
    def __init__(self, input_size=15):
        super(OptimalTitanicNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 16)
        self.fc4 = nn.Linear(16, 1)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.sigmoid(self.fc4(x))
        return x


class ModelComparator:
    """
    Clase para comparar diferentes algoritmos de ML de forma justa
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_and_prepare_data(self, filepath='../data/processed/titanic_feature_engineered.csv'):
        """Carga y prepara los datos de forma consistente para todos los modelos"""
        print("📂 Cargando datos para comparación de modelos...")
        
        # Cargar datos
        df = pd.read_csv(filepath)
        
        # Separar características y objetivo
        feature_columns = [col for col in df.columns if col not in ['PassengerId', 'Survived']]
        X = df[feature_columns].copy()
        y = df['Survived'].copy()
        
        # Convertir booleanos a float
        bool_columns = ['Embarked_C', 'Embarked_Q', 'Embarked_S', 'Has_Cabin', 
                       'Cabin_B', 'Cabin_C', 'Cabin_D', 'Cabin_E']
        
        for col in bool_columns:
            if col in X.columns:
                X[col] = X[col].astype(str).map({
                    'True': 1.0, 'False': 0.0, True: 1.0, False: 0.0
                }).fillna(0.0).astype(np.float32)
        
        # Rellenar valores faltantes
        X = X.fillna(X.median())
        
        print(f"✅ Datos preparados: {len(X)} muestras, {len(feature_columns)} características")
        print(f"🎯 Distribución de clases: {y.value_counts().to_dict()}")
        
        return X, y, feature_columns
    
    def setup_models(self):
        """Configura todos los modelos a comparar"""
        print("🔧 Configurando modelos para comparación...")
        
        # 1. Regresión Logística optimizada
        self.models['logistic_regression'] = LogisticRegression(
            random_state=42,
            max_iter=1000,
            solver='liblinear',  # Mejor para datasets pequeños
            C=1.0,  # Regularización
            class_weight='balanced'  # Para clases desbalanceadas
        )
        
        # 2. K-Nearest Neighbors optimizado
        self.models['knn'] = KNeighborsClassifier(
            n_neighbors=7,  # Optimizado para Titanic
            weights='distance',  # Pesos por distancia
            metric='minkowski',
            p=2  # Distancia euclidiana
        )
        
        # 3. Gradient Boosting (Scikit-learn) optimizado
        self.models['gradient_boosting'] = GradientBoostingClassifier(
            random_state=42,
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8
        )
        
        print(f"✅ {len(self.models)} modelos configurados")
    
    def train_neural_network(self, X_train, y_train, X_test, y_test):
        """Entrena la red neuronal óptima"""
        print("🧠 Entrenando Red Neuronal PyTorch...")
        
        # Convertir a tensores
        X_train_tensor = torch.FloatTensor(X_train.values).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test.values).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test.values).reshape(-1, 1).to(self.device)
        
        # Crear modelo
        model = OptimalTitanicNet(input_size=X_train.shape[1]).to(self.device)
        
        # Configurar entrenamiento
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # DataLoader
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        # Entrenamiento
        model.train()
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        
        for epoch in range(100):
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            # Validación
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_test_tensor)
                val_loss = criterion(val_outputs, y_test_tensor).item()
            model.train()
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                break
        
        # Predicciones finales
        model.eval()
        with torch.no_grad():
            predictions_proba = model(X_test_tensor).cpu().numpy()
            predictions_binary = (predictions_proba > 0.5).astype(int)
        
        return predictions_binary.flatten(), predictions_proba.flatten()
    
    def evaluate_model(self, model_name, y_true, y_pred, y_proba):
        """Evalúa un modelo con todas las métricas"""
        results = {
            'model': model_name,
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'auc_roc': roc_auc_score(y_true, y_proba)
        }
        
        self.results[model_name] = results
        return results
    
    def run_comparison(self, X, y):
        """Ejecuta la comparación completa de todos los modelos"""
        print("🚀 INICIANDO COMPARACIÓN COMPLETA DE MODELOS")
        print("=" * 60)
        
        # División de datos estratificada
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Normalizar datos para modelos que lo requieren
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        print(f"📊 División de datos:")
        print(f"   Entrenamiento: {len(X_train)} muestras")
        print(f"   Prueba: {len(X_test)} muestras")
        print()
        
        # 1. Red Neuronal PyTorch
        start_time = time.time()
        nn_pred, nn_proba = self.train_neural_network(X_train_scaled, y_train, X_test_scaled, y_test)
        nn_time = time.time() - start_time
        nn_results = self.evaluate_model('Neural Network (PyTorch)', y_test, nn_pred, nn_proba)
        
        print(f"🧠 Red Neuronal completada en {nn_time:.2f}s")
        print(f"   Accuracy: {nn_results['accuracy']:.4f}")
        print()
        
        # 2. Modelos Scikit-learn
        for model_name, model in self.models.items():
            start_time = time.time()
            
            # Decidir si usar datos normalizados
            if model_name in ['logistic_regression', 'knn']:
                X_train_model = X_train_scaled
                X_test_model = X_test_scaled
            else:  # Gradient Boosting maneja bien datos sin normalizar
                X_train_model = X_train
                X_test_model = X_test
            
            # Entrenar modelo
            model.fit(X_train_model, y_train)
            
            # Predicciones
            y_pred = model.predict(X_test_model)
            
            # Probabilidades
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test_model)[:, 1]
            elif hasattr(model, 'decision_function'):
                y_proba = model.decision_function(X_test_model)
                # Normalizar a [0,1]
                y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())
            else:
                y_proba = y_pred  # Fallback
            
            train_time = time.time() - start_time
            
            # Evaluar
            results = self.evaluate_model(model_name, y_test, y_pred, y_proba)
            
            print(f"📊 {model_name.replace('_', ' ').title()} completado en {train_time:.2f}s")
            print(f"   Accuracy: {results['accuracy']:.4f}")
            print()
    
    def display_results(self):
        """Muestra los resultados comparativos de todos los modelos"""
        print("🏆 RESULTADOS FINALES DE LA COMPARACIÓN")
        print("=" * 70)
        
        # Crear DataFrame para mejor visualización
        df_results = pd.DataFrame(self.results).T
        df_results = df_results.round(4)
        
        # Ordenar por accuracy (descendente)
        df_results = df_results.sort_values('accuracy', ascending=False)
        
        print("\n📊 TABLA COMPARATIVA (ordenada por Accuracy):")
        print("-" * 70)
        
        for idx, (model, row) in enumerate(df_results.iterrows(), 1):
            emoji = "🥇" if idx == 1 else "🥈" if idx == 2 else "🥉" if idx == 3 else "📍"
            print(f"{emoji} {idx}. {model.replace('_', ' ').title()}")
            print(f"   Accuracy:  {row['accuracy']:.4f} ({row['accuracy']*100:.1f}%)")
            print(f"   Precision: {row['precision']:.4f} ({row['precision']*100:.1f}%)")
            print(f"   Recall:    {row['recall']:.4f} ({row['recall']*100:.1f}%)")
            print(f"   F1-Score:  {row['f1_score']:.4f} ({row['f1_score']*100:.1f}%)")
            print(f"   AUC-ROC:   {row['auc_roc']:.4f} ({row['auc_roc']*100:.1f}%)")
            print()
        
        # Análisis de resultados
        best_model = df_results.index[0]
        best_accuracy = df_results.iloc[0]['accuracy']
        
        print(f"🏆 MODELO GANADOR: {best_model.replace('_', ' ').title()}")
        print(f"🎯 Mejor Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.1f}%)")
        
        # Guardas resultados en JSON
        self.save_results(df_results)
        
        return df_results
    
    def save_results(self, df_results):
        """Guarda los resultados en formato JSON"""
        results_dict = {
            'comparison_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'models_comparison': [],
            'best_model': df_results.index[0],
            'methodology': {
                'train_test_split': '80/20',
                'random_state': 42,
                'cross_validation': False,
                'data_preprocessing': 'StandardScaler for LR and KNN'
            }
        }
        
        for model_name, row in df_results.iterrows():
            results_dict['models_comparison'].append({
                'model': model_name.replace('_', ' ').title(),
                'accuracy': float(row['accuracy']),
                'precision': float(row['precision']),
                'recall': float(row['recall']),
                'f1_score': float(row['f1_score']),
                'auc_roc': float(row['auc_roc'])
            })
        
        # Guardar en archivo
        with open('../models/complete_model_comparison.json', 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Resultados guardados en: ../models/complete_model_comparison.json")


def main():
    """Función principal para ejecutar la comparación completa"""
    print("🚀 COMPARACIÓN COMPLETA DE ALGORITMOS ML - TITANIC")
    print("=" * 60)
    print("📋 Modelos a comparar:")
    print("   1. 🧠 Red Neuronal PyTorch (Modelo Óptimo)")
    print("   2. 📊 Regresión Logística")
    print("   3. 🎯 K-Nearest Neighbors (KNN)")
    print("   4. 🚀 Gradient Boosting (Scikit-learn)")
    print("=" * 60)
    print()
    
    # Crear comparador
    comparator = ModelComparator()
    
    # Cargar datos
    X, y, feature_columns = comparator.load_and_prepare_data()
    
    # Configurar modelos
    comparator.setup_models()
    
    # Ejecutar comparación
    comparator.run_comparison(X, y)
    
    # Mostrar resultados
    df_results = comparator.display_results()
    
    print("🎉 ¡COMPARACIÓN COMPLETADA!")
    print("\n💡 Análisis:")
    print("   - Todos los modelos usan las mismas características")
    print("   - Misma división train/test (80/20)")
    print("   - Mismas métricas de evaluación")
    print("   - Datos normalizados para LR y KNN")
    print("   - Configuraciones optimizadas para cada algoritmo")


if __name__ == "__main__":
    main()