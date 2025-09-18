"""
Modelo funcional de PyTorch para predicción de supervivencia del Titanic
Basado en los datos procesados con feature engineering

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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Importaciones opcionales para visualización
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False


class TitanicNet(nn.Module):
    """
    Red neuronal simple para predicción de supervivencia del Titanic
    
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
    """
    
    def __init__(self):
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_columns = None
        self.training_history = {'train_loss': [], 'val_loss': []}
        
    def load_processed_data(self, filepath='../data/processed/titanic_feature_engineered.csv'):
        """
        Carga los datos procesados con feature engineering
        
        Args:
            filepath (str): Ruta al archivo de datos procesados
            
        Returns:
            tuple: (X, y) características y variable objetivo
        """
        print("📂 Cargando datos procesados...")
        
        df = pd.read_csv(filepath)
        
        # Separar características y variable objetivo
        feature_cols = [col for col in df.columns if col not in ['PassengerId', 'Survived']]
        X = df[feature_cols]
        y = df['Survived']
        
        self.feature_columns = feature_cols
        
        print(f"✅ Datos cargados: {X.shape[0]} muestras, {X.shape[1]} características")
        print(f"🎯 Distribución de clases: {y.value_counts().to_dict()}")
        
        return X, y
    
    def train_model(self, X, y, test_size=0.2, epochs=100, batch_size=32, learning_rate=0.001):
        """
        Entrena el modelo de red neuronal
        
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
        
        # Entrenamiento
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
        self.evaluate_model(X_test_tensor, y_test_tensor)
        
        print("✅ Entrenamiento completado!")
        
        return X_test_tensor, y_test_tensor
    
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
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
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
    
    def plot_training_history(self):
        """
        Visualiza el historial de entrenamiento
        """
        if not self.training_history['train_loss']:
            print("No hay historial de entrenamiento para mostrar")
            return
        
        if not HAS_PLOTTING:
            print("⚠️ matplotlib no está disponible. No se puede mostrar el gráfico.")
            print("📊 Historial de entrenamiento:")
            print(f"   Pérdida final de entrenamiento: {self.training_history['train_loss'][-1]:.4f}")
            print(f"   Pérdida final de validación: {self.training_history['val_loss'][-1]:.4f}")
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_history['train_loss'], label='Pérdida de Entrenamiento', color='blue')
        plt.plot(self.training_history['val_loss'], label='Pérdida de Validación', color='red')
        plt.title('Historial de Entrenamiento')
        plt.xlabel('Época')
        plt.ylabel('Pérdida (BCE Loss)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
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


def test_model_functionality():
    """
    Función de test para verificar que el modelo funciona correctamente
    """
    print("🧪 TESTING FUNCIONALIDAD DEL MODELO")
    print("=" * 50)
    
    # Crear predictor
    predictor = TitanicPredictor()
    
    # Cargar datos procesados
    try:
        X, y = predictor.load_processed_data()
        print("✅ Datos cargados correctamente")
    except Exception as e:
        print(f"❌ Error cargando datos: {e}")
        return False
    
    # Entrenar modelo (versión rápida para test)
    try:
        print("\n🚀 Entrenando modelo (versión rápida para test)...")
        X_test, y_test = predictor.train_model(X, y, epochs=50)
        print("✅ Modelo entrenado correctamente")
    except Exception as e:
        print(f"❌ Error entrenando modelo: {e}")
        return False
    
    # Test de predicciones
    try:
        print("\n🔮 Probando predicciones...")
        
        # Tomar una muestra pequeña para test
        sample_X = X.head(5)
        sample_y = y.head(5)
        
        predictions, probabilities = predictor.predict(sample_X)
        
        print("📋 Resultados de predicción:")
        for i in range(len(sample_X)):
            real = sample_y.iloc[i]
            pred = predictions[i]
            prob = probabilities[i]
            status = "✅ Correcto" if pred == real else "❌ Incorrecto"
            print(f"   Muestra {i+1}: Real={real}, Pred={pred}, Prob={prob:.3f} {status}")
        
        print("✅ Predicciones funcionando correctamente")
    except Exception as e:
        print(f"❌ Error en predicciones: {e}")
        return False
    
    # Test de guardado/carga
    try:
        print("\n💾 Probando guardado y carga...")
        
        # Guardar modelo
        predictor.save_model('../models/test_model.pth')
        
        # Crear nuevo predictor y cargar modelo
        new_predictor = TitanicPredictor()
        new_predictor.load_model('../models/test_model.pth')
        
        # Verificar que funciona igual
        test_predictions, _ = new_predictor.predict(sample_X)
        original_predictions, _ = predictor.predict(sample_X)
        
        if np.array_equal(test_predictions, original_predictions):
            print("✅ Guardado y carga funcionando correctamente")
        else:
            print("❌ Error: predicciones diferentes después de cargar")
            return False
            
    except Exception as e:
        print(f"❌ Error en guardado/carga: {e}")
        return False
    
    print("\n🎉 ¡TODOS LOS TESTS PASARON EXITOSAMENTE!")
    print("El modelo está funcionando correctamente y listo para usar.")
    
    return True


def create_sample_predictions():
    """
    Crea predicciones de ejemplo con casos interesantes
    """
    print("\n🎭 CREANDO PREDICCIONES DE EJEMPLO")
    print("=" * 40)
    
    # Cargar predictor entrenado
    predictor = TitanicPredictor()
    
    try:
        predictor.load_model('../models/test_model.pth')
    except:
        print("⚠️ No se encontró modelo entrenado. Entrenando uno nuevo...")
        X, y = predictor.load_processed_data()
        predictor.train_model(X, y, epochs=50)
        predictor.save_model('../models/test_model.pth')
    
    # Crear casos de ejemplo
    sample_cases = [
        {
            'name': 'Mujer joven, primera clase',
            'features': [1, 0, 1, True, False, False, 1, False, False, False, False, -1.0, -0.5, 0.0, 2.0]
        },
        {
            'name': 'Hombre adulto, tercera clase',
            'features': [3, 1, 3, False, False, True, 0, False, False, False, False, 0.0, 0.0, 0.0, -1.0]
        },
        {
            'name': 'Niño, segunda clase',
            'features': [2, 1, 0, False, False, True, 0, False, False, False, False, -2.0, 1.0, 1.0, 0.5]
        }
    ]
    
    print("📋 Predicciones para casos de ejemplo:")
    print("-" * 45)
    
    for case in sample_cases:
        # Crear DataFrame con las características
        features_df = pd.DataFrame([case['features']], columns=predictor.feature_columns)
        
        # Hacer predicción
        predictions, probabilities = predictor.predict(features_df)
        
        result = "Sobrevivió" if predictions[0] == 1 else "No sobrevivió"
        confidence = probabilities[0]
        
        print(f"\n👤 {case['name']}:")
        print(f"   Resultado: {result}")
        print(f"   Confianza: {confidence:.3f} ({confidence*100:.1f}%)")
        
        if confidence > 0.7:
            print("   📈 Alta probabilidad")
        elif confidence < 0.3:
            print("   📉 Baja probabilidad")
        else:
            print("   ⚖️ Probabilidad intermedia")


if __name__ == "__main__":
    # Ejecutar test de funcionalidad
    if test_model_functionality():
        # Si el test pasa, crear predicciones de ejemplo
        create_sample_predictions()
    else:
        print("❌ Los tests fallaron. Revisa los errores arriba.")
