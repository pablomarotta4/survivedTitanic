"""
Modelo final y funcional de PyTorch para predicción de supervivencia del Titanic
Versión optimizada y lista para producción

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
import warnings
warnings.filterwarnings('ignore')


class TitanicNet(nn.Module):
    """
    Red neuronal optimizada para predicción de supervivencia del Titanic
    
    Arquitectura:
    - Capa de entrada: 15 características
    - Capa oculta 1: 64 neuronas con ReLU y Dropout
    - Capa oculta 2: 32 neuronas con ReLU y Dropout  
    - Capa oculta 3: 16 neuronas con ReLU
    - Capa de salida: 1 neurona con Sigmoid
    """
    
    def __init__(self, input_size=15):
        super(TitanicNet, self).__init__()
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


class TitanicPredictor:
    """
    Clase principal para entrenar y usar el modelo de predicción del Titanic
    Versión optimizada y lista para producción
    """
    
    def __init__(self):
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_columns = None
        self.training_history = {'train_loss': [], 'val_loss': []}
        
    def load_and_prepare_data(self, filepath='../data/processed/titanic_feature_engineered.csv'):
        """
        Carga y prepara los datos procesados
        
        Args:
            filepath (str): Ruta al archivo de datos procesados
            
        Returns:
            tuple: (X, y) características y variable objetivo procesadas
        """
        print("📂 Cargando y preparando datos...")
        
        # Cargar datos
        df = pd.read_csv(filepath)
        
        # Separar características y variable objetivo
        feature_cols = [col for col in df.columns if col not in ['PassengerId', 'Survived']]
        X = df[feature_cols].copy()
        y = df['Survived'].copy()
        
        # Convertir columnas booleanas de string a bool
        bool_cols = ['Embarked_C', 'Embarked_Q', 'Embarked_S', 'Has_Cabin', 'Cabin_B', 'Cabin_C', 'Cabin_D', 'Cabin_E']
        for col in bool_cols:
            if col in X.columns:
                X[col] = X[col].map({'True': True, 'False': False, True: True, False: False})
        
        # Asegurar que todos los datos sean numéricos
        X = X.astype(np.float32)
        y = y.astype(np.float32)
        
        self.feature_columns = feature_cols
        
        print(f"✅ Datos preparados: {X.shape[0]} muestras, {X.shape[1]} características")
        print(f"🎯 Distribución de clases: {y.value_counts().to_dict()}")
        
        return X, y
    
    def train_model(self, X, y, test_size=0.2, epochs=100, batch_size=32, learning_rate=0.001):
        """
        Entrena el modelo de red neuronal con early stopping
        
        Args:
            X (pd.DataFrame): Características
            y (pd.Series): Variable objetivo
            test_size (float): Proporción para conjunto de prueba
            epochs (int): Número de épocas
            batch_size (int): Tamaño del lote
            learning_rate (float): Tasa de aprendizaje
        """
        print("🚀 Iniciando entrenamiento del modelo...")
        
        # División train/test estratificada
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Convertir a tensores
        X_train_tensor = torch.FloatTensor(X_train.values).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test.values).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test.values).reshape(-1, 1).to(self.device)
        
        # Crear modelo
        input_size = X_train.shape[1]
        self.model = TitanicNet(input_size).to(self.device)
        
        # Configurar optimizador y función de pérdida
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        
        # Crear DataLoader
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Entrenamiento con early stopping
        self.model.train()
        best_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        print(f"📊 Entrenando por {epochs} épocas...")
        print(f"🔧 Dispositivo: {self.device}")
        print(f"📦 Tamaño de lote: {batch_size}")
        print(f"🎓 Tasa de aprendizaje: {learning_rate}")
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            # Entrenar en lotes
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_train_loss = epoch_loss / len(train_loader)
            
            # Validación
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_test_tensor)
                val_loss = criterion(val_outputs, y_test_tensor).item()
            self.model.train()
            
            # Guardar historial
            self.training_history['train_loss'].append(avg_train_loss)
            self.training_history['val_loss'].append(val_loss)
            
            # Early stopping
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            # Mostrar progreso
            if (epoch + 1) % 20 == 0:
                print(f"Época {epoch+1:3d}/{epochs} | "
                      f"Train Loss: {avg_train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f}")
            
            if patience_counter >= patience:
                print(f"⏹️ Early stopping en época {epoch+1}")
                break
        
        # Cargar mejor modelo
        self.model.load_state_dict(best_model_state)
        
        # Evaluar modelo final
        metrics = self.evaluate_model(X_test_tensor, y_test_tensor)
        
        print("✅ Entrenamiento completado!")
        
        return X_test_tensor, y_test_tensor, metrics
    
    def evaluate_model(self, X_test, y_test):
        """
        Evalúa el rendimiento del modelo
        
        Args:
            X_test (torch.Tensor): Características de prueba
            y_test (torch.Tensor): Variable objetivo de prueba
        """
        print("\n📊 Evaluando modelo...")
        
        self.model.eval()
        with torch.no_grad():
            y_pred_proba = self.model(X_test).cpu().numpy().flatten()
            y_pred = (y_pred_proba > 0.5).astype(int)
            y_true = y_test.cpu().numpy().flatten()
        
        # Calcular métricas
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, y_pred_proba)
        
        print(f"🎯 Accuracy:  {accuracy:.4f} ({accuracy*100:.1f}%)")
        print(f"🎯 Precision: {precision:.4f} ({precision*100:.1f}%)")
        print(f"🎯 Recall:    {recall:.4f} ({recall*100:.1f}%)")
        print(f"🎯 F1-Score:  {f1:.4f} ({f1*100:.1f}%)")
        print(f"🎯 AUC-ROC:   {auc:.4f} ({auc*100:.1f}%)")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'true_labels': y_true
        }
    
    def predict(self, X):
        """
        Realiza predicciones con el modelo entrenado
        
        Args:
            X (np.array o pd.DataFrame): Características para predicción
            
        Returns:
            tuple: (predicciones_binarias, probabilidades)
        """
        if self.model is None:
            raise ValueError("El modelo no ha sido entrenado aún")
        
        # Convertir a tensor
        if isinstance(X, pd.DataFrame):
            X_tensor = torch.FloatTensor(X.values).to(self.device)
        else:
            X_tensor = torch.FloatTensor(X).to(self.device)
        
        # Hacer predicciones
        self.model.eval()
        with torch.no_grad():
            probabilities = self.model(X_tensor).cpu().numpy().flatten()
            predictions = (probabilities > 0.5).astype(int)
        
        return predictions, probabilities
    
    def predict_single_passenger(self, passenger_data):
        """
        Predice la supervivencia de un solo pasajero
        
        Args:
            passenger_data (dict): Diccionario con características del pasajero
            
        Returns:
            dict: Resultado de la predicción
        """
        # Crear DataFrame con las características
        passenger_df = pd.DataFrame([passenger_data], columns=self.feature_columns)
        
        # Convertir columnas booleanas de string a bool
        bool_cols = ['Embarked_C', 'Embarked_Q', 'Embarked_S', 'Has_Cabin', 'Cabin_B', 'Cabin_C', 'Cabin_D', 'Cabin_E']
        for col in bool_cols:
            if col in passenger_df.columns:
                passenger_df[col] = passenger_df[col].map({'True': True, 'False': False, True: True, False: False})
        
        # Asegurar que todos los datos sean numéricos
        passenger_df = passenger_df.astype(np.float32)
        
        # Hacer predicción
        predictions, probabilities = self.predict(passenger_df)
        
        result = {
            'survived': bool(predictions[0]),
            'probability': float(probabilities[0]),
            'confidence_level': self._get_confidence_level(probabilities[0])
        }
        
        return result
    
    def _get_confidence_level(self, probability):
        """Determina el nivel de confianza basado en la probabilidad"""
        if probability > 0.8 or probability < 0.2:
            return "Alta"
        elif probability > 0.6 or probability < 0.4:
            return "Media"
        else:
            return "Baja"
    
    def save_model(self, filepath):
        """
        Guarda el modelo entrenado
        
        Args:
            filepath (str): Ruta donde guardar el modelo
        """
        if self.model is None:
            raise ValueError("No hay modelo entrenado para guardar")
        
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_class': TitanicNet,
            'input_size': len(self.feature_columns),
            'feature_columns': self.feature_columns,
            'training_history': self.training_history
        }, filepath)
        
        print(f"✅ Modelo guardado en: {filepath}")
    
    def load_model(self, filepath):
        """
        Carga un modelo previamente entrenado
        
        Args:
            filepath (str): Ruta del modelo a cargar
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Crear modelo
        input_size = checkpoint['input_size']
        self.model = checkpoint['model_class'](input_size).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Cargar información adicional
        self.feature_columns = checkpoint['feature_columns']
        self.training_history = checkpoint.get('training_history', {'train_loss': [], 'val_loss': []})
        
        print(f"✅ Modelo cargado desde: {filepath}")


def main():
    """
    Función principal para entrenar y demostrar el modelo
    """
    print("🚢 MODELO FINAL DE PREDICCIÓN DEL TITANIC")
    print("=" * 50)
    
    # Crear predictor
    predictor = TitanicPredictor()
    
    # Cargar y preparar datos
    X, y = predictor.load_and_prepare_data()
    
    # Entrenar modelo
    X_test, y_test, metrics = predictor.train_model(X, y, epochs=100)
    
    # Guardar modelo
    predictor.save_model('../models/titanic_final_model.pth')
    
    # Demostrar predicciones
    print("\n🔮 DEMOSTRACIÓN DE PREDICCIONES")
    print("-" * 40)
    
    # Casos de ejemplo
    example_cases = [
        {
            'name': 'Mujer joven, Primera clase',
            'data': {
                'Pclass': 1, 'Sex_Encoded': 0, 'Title_Encoded': 1, 'Embarked_C': True,
                'Embarked_Q': False, 'Embarked_S': False, 'Has_Cabin': True, 'Cabin_B': False,
                'Cabin_C': True, 'Cabin_D': False, 'Cabin_E': False, 'Age_std': -0.5,
                'SibSp_std': 0.0, 'Parch_robust': 0.0, 'Fare_robust': 2.0
            }
        },
        {
            'name': 'Hombre adulto, Tercera clase',
            'data': {
                'Pclass': 3, 'Sex_Encoded': 1, 'Title_Encoded': 3, 'Embarked_C': False,
                'Embarked_Q': False, 'Embarked_S': True, 'Has_Cabin': False, 'Cabin_B': False,
                'Cabin_C': False, 'Cabin_D': False, 'Cabin_E': False, 'Age_std': 0.0,
                'SibSp_std': 0.0, 'Parch_robust': 0.0, 'Fare_robust': -1.0
            }
        }
    ]
    
    for case in example_cases:
        result = predictor.predict_single_passenger(case['data'])
        
        print(f"\n👤 {case['name']}:")
        print(f"   Resultado: {'Sobrevivió' if result['survived'] else 'No sobrevivió'}")
        print(f"   Probabilidad: {result['probability']:.3f} ({result['probability']*100:.1f}%)")
        print(f"   Confianza: {result['confidence_level']}")
    
    print(f"\n🎉 ¡MODELO FINAL COMPLETADO!")
    print("El modelo está listo para usar en producción.")


if __name__ == "__main__":
    main()
