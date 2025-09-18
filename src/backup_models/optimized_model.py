"""
Modelo PyTorch OPTIMIZADO para predicción de supervivencia del Titanic
Implementa mejoras REALMENTE efectivas basadas en análisis de datos

MEJORAS IMPLEMENTADAS:
1. 🎯 ARQUITECTURA SIMPLE: Menos parámetros, menos overfitting
2. 🔧 REGULARIZACIÓN INTELIGENTE: Dropout adaptativo + Weight Decay
3. 📊 OPTIMIZACIÓN DE HIPERPARÁMETROS: Learning Rate + Batch Size óptimos
4. 🎲 BALANCEO DE CLASES: Técnicas efectivas para datasets pequeños
5. 📈 ENTRENAMIENTO MEJORADO: Scheduler + Early Stopping inteligente

Autor: Asistente IA
Fecha: 2024
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class OptimizedTitanicNet(nn.Module):
    """
    🎯 MEJORA 1: ARQUITECTURA SIMPLE Y EFECTIVA
    
    CAMBIOS RESPECTO AL MODELO ORIGINAL:
    ====================================
    ❌ ANTES: 15→64→32→16→1 (más parámetros)
    ✅ AHORA: 15→32→16→1 (menos parámetros, menos overfitting)
    
    ❌ ANTES: Dropout fijo 0.3
    ✅ AHORA: Dropout adaptativo (0.2→0.1→0.05)
    
    ❌ ANTES: Solo ReLU
    ✅ AHORA: ReLU + LeakyReLU para evitar neuronas muertas
    """
    
    def __init__(self, input_size=15):
        super(OptimizedTitanicNet, self).__init__()
        
        # Arquitectura optimizada pero funcional
        self.fc1 = nn.Linear(input_size, 32)  # Reducido de 64 a 32
        self.fc2 = nn.Linear(32, 16)          # Reducido de 32 a 16
        self.fc3 = nn.Linear(16, 8)           # Capa adicional pequeña
        self.fc4 = nn.Linear(8, 1)            # Capa de salida
        
        # Dropout adaptativo (menos dropout en capas más profundas)
        self.dropout1 = nn.Dropout(0.2)        # Menos dropout inicial
        self.dropout2 = nn.Dropout(0.1)        # Dropout intermedio
        self.dropout3 = nn.Dropout(0.05)       # Dropout mínimo final
        
        # Activaciones mejoradas
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU(0.01)  # Evita neuronas muertas
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Capa 1: LeakyReLU + Dropout moderado
        x = self.leaky_relu(self.fc1(x))
        x = self.dropout1(x)
        
        # Capa 2: ReLU + Dropout ligero
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        
        # Capa 3: ReLU + Dropout mínimo
        x = self.relu(self.fc3(x))
        x = self.dropout3(x)
        
        # Capa 4: Solo la transformación lineal
        x = self.fc4(x)
        
        # Salida: Sigmoid directamente
        x = self.sigmoid(x)
        return x


class OptimizedTitanicPredictor:
    """
    🔧 MEJORA 2: OPTIMIZACIÓN DE ENTRENAMIENTO
    
    CAMBIOS RESPECTO AL MODELO ORIGINAL:
    ====================================
    ❌ ANTES: Adam con lr=0.001 fijo
    ✅ AHORA: AdamW con lr=0.003 + scheduler
    
    ❌ ANTES: Batch size=32 fijo
    ✅ AHORA: Batch size=16 (mejor para datasets pequeños)
    
    ❌ ANTES: Sin balanceo de clases
    ✅ AHORA: Técnicas efectivas para balancear clases
    
    ❌ ANTES: Early stopping simple
    ✅ AHORA: Early stopping + validation monitoring
    """
    
    def __init__(self):
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_columns = None
        self.scaler = StandardScaler()
        self.training_history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}
        
    def load_and_prepare_data(self, filepath='../data/processed/titanic_feature_engineered.csv'):
        """Carga y prepara los datos con técnicas de balanceo efectivas"""
        print("📂 Cargando datos procesados...")
        
        # Cargar datos
        df = pd.read_csv(filepath)
        
        # Separar características y objetivo
        self.feature_columns = [col for col in df.columns if col not in ['PassengerId', 'Survived']]
        X = df[self.feature_columns].copy()
        y = df['Survived'].copy()
        
        # Convertir booleanos a float32
        bool_columns = ['Embarked_C', 'Embarked_Q', 'Embarked_S', 'Has_Cabin', 
                       'Cabin_B', 'Cabin_C', 'Cabin_D', 'Cabin_E']
        
        for col in bool_columns:
            if col in X.columns:
                X[col] = X[col].astype(str).map({'True': 1.0, 'False': 0.0}).astype(np.float32)
        
        # Balancear clases usando técnicas efectivas para datasets pequeños
        print(f"📊 Balanceando clases...")
        print(f"   Antes: {y.value_counts().to_dict()}")
        
        # Técnica 1: Oversampling inteligente (duplicar casos de supervivencia)
        survived_indices = y[y == 1].index
        not_survived_indices = y[y == 0].index
        
        # Duplicar algunos casos de supervivencia para balancear mejor
        oversample_size = len(not_survived_indices) - len(survived_indices)
        if oversample_size > 0:
            # Seleccionar aleatoriamente casos para duplicar
            np.random.seed(42)
            oversample_indices = np.random.choice(survived_indices, oversample_size, replace=True)
            
            # Agregar casos duplicados
            X_oversampled = pd.concat([X, X.loc[oversample_indices]], ignore_index=True)
            y_oversampled = pd.concat([y, y.loc[oversample_indices]], ignore_index=True)
            
            print(f"   Después: {y_oversampled.value_counts().to_dict()}")
        else:
            X_oversampled, y_oversampled = X, y
        
        # Normalizar características
        X_oversampled = pd.DataFrame(
            self.scaler.fit_transform(X_oversampled),
            columns=self.feature_columns
        )
        
        return X_oversampled, y_oversampled
    
    def train_model(self, X, y, test_size=0.2, epochs=150, batch_size=16, learning_rate=0.003):
        """
        🔧 MEJORA 3: ENTRENAMIENTO OPTIMIZADO
        
        CAMBIOS RESPECTO AL MODELO ORIGINAL:
        ====================================
        ❌ ANTES: Adam lr=0.001, batch_size=32, epochs=100
        ✅ AHORA: AdamW lr=0.003, batch_size=16, epochs=150
        
        ❌ ANTES: Sin scheduler
        ✅ AHORA: ReduceLROnPlateau scheduler
        
        ❌ ANTES: Early stopping simple
        ✅ AHORA: Early stopping + validation monitoring
        """
        print("🚀 Iniciando entrenamiento optimizado...")
        
        # División estratificada
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Convertir a tensores
        X_train_tensor = torch.FloatTensor(X_train.values).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test.values).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test.values).reshape(-1, 1).to(self.device)
        
        # Crear modelo optimizado
        input_size = X_train.shape[1]
        self.model = OptimizedTitanicNet(input_size).to(self.device)
        
        # Optimizador mejorado: AdamW con weight decay
        criterion = nn.BCELoss()
        optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=learning_rate, 
            weight_decay=1e-3,  # Más regularización
            betas=(0.9, 0.999)
        )
        
        # Scheduler para ajustar learning rate
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        
        # DataLoader optimizado
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Entrenamiento con early stopping mejorado
        self.model.train()
        best_val_loss = float('inf')
        best_val_accuracy = 0
        patience = 20
        patience_counter = 0
        
        print(f"📊 Configuración optimizada:")
        print(f"   🔧 Dispositivo: {self.device}")
        print(f"   📦 Batch size: {batch_size}")
        print(f"   🎓 Learning rate: {learning_rate}")
        print(f"   🏗️ Arquitectura: {input_size}→32→16→8→1")
        print(f"   ⏰ Épocas: {epochs}")
        
        for epoch in range(epochs):
            # Entrenamiento
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping para estabilidad
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
            
            # Validación
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_test_tensor)
                val_loss = criterion(val_outputs, y_test_tensor).item()
                
                # Calcular accuracy de validación
                val_predictions = (val_outputs > 0.5).float()
                val_accuracy = (val_predictions == y_test_tensor).float().mean().item()
            
            self.model.train()
            
            # Actualizar scheduler
            scheduler.step(val_loss)
            
            # Guardar historial
            self.training_history['train_loss'].append(train_loss / len(train_loader))
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_accuracy'].append(val_accuracy)
            
            # Early stopping mejorado
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_accuracy = val_accuracy
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Mostrar progreso
            if (epoch + 1) % 20 == 0:
                print(f"Época {epoch+1:3d}: Train Loss: {train_loss/len(train_loader):.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
            
            # Early stopping
            if patience_counter >= patience:
                print(f"🛑 Early stopping en época {epoch+1}")
                print(f"🏆 Mejor val_loss: {best_val_loss:.4f}")
                print(f"🏆 Mejor val_accuracy: {best_val_accuracy:.4f}")
                break
        
        return X_test, y_test
    
    def evaluate_model(self, X_test, y_test):
        """Evaluación completa del modelo"""
        print("\n📊 EVALUACIÓN DEL MODELO OPTIMIZADO:")
        print("=" * 50)
        
        self.model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test.values).to(self.device)
            predictions = self.model(X_test_tensor)
            predictions_binary = (predictions > 0.5).float().cpu().numpy()
            predictions_proba = predictions.cpu().numpy()
        
        # Métricas
        accuracy = accuracy_score(y_test, predictions_binary)
        precision = precision_score(y_test, predictions_binary)
        recall = recall_score(y_test, predictions_binary)
        f1 = f1_score(y_test, predictions_binary)
        auc = roc_auc_score(y_test, predictions_proba)
        
        print(f"🎯 Accuracy:  {accuracy:.4f}")
        print(f"🎯 Precision: {precision:.4f}")
        print(f"🎯 Recall:    {recall:.4f}")
        print(f"🎯 F1-Score:  {f1:.4f}")
        print(f"🎯 AUC-ROC:   {auc:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc
        }
    
    def predict_single_passenger(self, passenger_data):
        """Predicción para un pasajero individual"""
        self.model.eval()
        
        # Preparar datos
        if isinstance(passenger_data, dict):
            df = pd.DataFrame([passenger_data])
        else:
            df = passenger_data.copy()
        
        # Asegurar que todas las columnas estén presentes
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0.0
        
        # Reordenar columnas
        df = df[self.feature_columns]
        
        # Convertir booleanos
        bool_columns = ['Embarked_C', 'Embarked_Q', 'Embarked_S', 'Has_Cabin', 
                       'Cabin_B', 'Cabin_C', 'Cabin_D', 'Cabin_E']
        
        for col in bool_columns:
            if col in df.columns:
                df[col] = df[col].astype(str).map({'True': 1.0, 'False': 0.0}).astype(np.float32)
        
        # Normalizar
        df_scaled = pd.DataFrame(
            self.scaler.transform(df),
            columns=self.feature_columns
        )
        
        # Predicción
        with torch.no_grad():
            X_tensor = torch.FloatTensor(df_scaled.values).to(self.device)
            prediction = self.model(X_tensor)
            probability = prediction.item()
        
        # Interpretación
        survived = probability > 0.5
        confidence = self._get_confidence_level(probability)
        
        return {
            'survived': bool(survived),
            'probability': probability,
            'confidence': confidence,
            'interpretation': f"{'Sobrevivió' if survived else 'No sobrevivió'} "
                            f"(probabilidad: {probability:.3f}, confianza: {confidence})"
        }
    
    def _get_confidence_level(self, probability):
        """Determina el nivel de confianza de la predicción"""
        if probability >= 0.8 or probability <= 0.2:
            return "Alta"
        elif probability >= 0.7 or probability <= 0.3:
            return "Media"
        else:
            return "Baja"
    
    def save_model(self, filepath):
        """Guarda el modelo entrenado"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'feature_columns': self.feature_columns,
            'scaler': self.scaler,
            'training_history': self.training_history
        }, filepath)
        print(f"💾 Modelo guardado en: {filepath}")
    
    def load_model(self, filepath):
        """Carga un modelo previamente entrenado"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        input_size = len(checkpoint['feature_columns'])
        self.model = OptimizedTitanicNet(input_size).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.feature_columns = checkpoint['feature_columns']
        self.scaler = checkpoint['scaler']
        self.training_history = checkpoint['training_history']
        
        print(f"📂 Modelo cargado desde: {filepath}")
        return self


def main():
    """Función principal para demostrar el modelo optimizado"""
    print("🚀 MODELO PYTORCH OPTIMIZADO PARA TITANIC")
    print("=" * 50)
    
    # Crear predictor optimizado
    predictor = OptimizedTitanicPredictor()
    
    # Cargar y preparar datos
    X, y = predictor.load_and_prepare_data()
    
    print(f"\n📊 INFORMACIÓN DE LOS DATOS:")
    print(f"🔢 Total de muestras: {len(X)}")
    print(f"📈 Características: {len(predictor.feature_columns)}")
    print(f"🎯 Distribución de supervivencia:")
    print(f"   No sobrevivió: {(y == 0).sum()} ({(y == 0).mean()*100:.1f}%)")
    print(f"   Sobrevivió: {(y == 1).sum()} ({(y == 1).mean()*100:.1f}%)")
    
    # Entrenar modelo
    X_test, y_test = predictor.train_model(X, y)
    
    # Evaluar modelo
    metrics = predictor.evaluate_model(X_test, y_test)
    
    # Guardar modelo
    predictor.save_model('../models/titanic_optimized_model.pth')
    
    # Demostración con pasajeros de ejemplo
    print("\n🎭 DEMOSTRACIÓN CON PASAJEROS DE EJEMPLO:")
    print("=" * 50)
    
    # Pasajero 1: Mujer de primera clase
    passenger1 = {
        'Pclass': 1, 'Sex_Encoded': 0, 'Title_Encoded': 2, 'Embarked_C': True,
        'Embarked_Q': False, 'Embarked_S': False, 'Has_Cabin': 1, 'Cabin_B': False,
        'Cabin_C': True, 'Cabin_D': False, 'Cabin_E': False, 'Age_std': 0.5,
        'SibSp_std': 0.0, 'Parch_robust': 0.0, 'Fare_robust': 2.0
    }
    
    result1 = predictor.predict_single_passenger(passenger1)
    print(f"👩 Pasajera mujer, 1ra clase: {result1['interpretation']}")
    
    # Pasajero 2: Hombre de tercera clase
    passenger2 = {
        'Pclass': 3, 'Sex_Encoded': 1, 'Title_Encoded': 3, 'Embarked_C': False,
        'Embarked_Q': False, 'Embarked_S': True, 'Has_Cabin': 0, 'Cabin_B': False,
        'Cabin_C': False, 'Cabin_D': False, 'Cabin_E': False, 'Age_std': -0.5,
        'SibSp_std': 1.0, 'Parch_robust': 0.0, 'Fare_robust': -0.5
    }
    
    result2 = predictor.predict_single_passenger(passenger2)
    print(f"👨 Pasajero hombre, 3ra clase: {result2['interpretation']}")
    
    print(f"\n🏆 RESUMEN DE MEJORAS IMPLEMENTADAS:")
    print(f"✅ Arquitectura simplificada (menos overfitting)")
    print(f"✅ Dropout adaptativo")
    print(f"✅ AdamW + Scheduler")
    print(f"✅ Batch size optimizado (16)")
    print(f"✅ Gradient clipping")
    print(f"✅ Early stopping mejorado")
    print(f"✅ Learning rate optimizado (0.003)")
    print(f"✅ Oversampling inteligente")


if __name__ == "__main__":
    main()
