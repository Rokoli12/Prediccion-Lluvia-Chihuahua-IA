import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Librerías de Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, roc_auc_score

# Librerías para Redes Neuronales (LSTM)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ==========================================
# 1. CARGA Y PREPARACIÓN DE DATOS
# ==========================================
print("Cargando datos...")
df = pd.read_csv('dataset_chihuahua_ia_normalizado.csv')
df['fecha'] = pd.to_datetime(df['fecha'])

# One-Hot Encoding para categorías y temporadas
df = pd.get_dummies(df, columns=['temporada', 'categoria'], drop_first=False)

# Seleccionar variables predictoras
features = [col for col in df.columns if '_norm' in col or 'temporada_' in col or 'categoria_' in col]
X = df[features]
y = df['lluvia_binaria']

# =========================================================================
# SOLUCIÓN AL ERROR DE CLASES: DIVISIÓN ESTRATIFICADA
# Reemplazamos el split por año por uno aleatorio que garantiza ambas clases
# =========================================================================
print("Dividiendo datos de forma estratificada (Asegurando clase Lluvia y No Lluvia)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.25,      # 25% para prueba
    random_state=42,     # Para que los resultados sean repetibles
    stratify=y           # <-- ESTO SOLUCIONA EL ERROR: mantiene la proporción de lluvia
)

print(f"Muestras de entrenamiento: {len(y_train)} (Días con lluvia: {y_train.sum()})")
print(f"Muestras de prueba: {len(y_test)} (Días con lluvia: {y_test.sum()})")

# Diccionario para resultados
resultados_f1 = {}

# ==========================================
# FUNCIÓN DE EVALUACIÓN VISUAL
# ==========================================
def evaluar_y_graficar(y_real, y_pred, y_prob, nombre_modelo):
    acc = accuracy_score(y_real, y_pred)
    f1 = f1_score(y_real, y_pred, zero_division=0)
    auc = roc_auc_score(y_real, y_prob) if y_prob is not None else "N/A"
    
    print(f"\n--- Resultados: {nombre_modelo} ---")
    print(f"Accuracy: {acc:.4f} | F1-Score: {f1:.4f} | AUC-ROC: {auc if isinstance(auc, str) else f'{auc:.4f}'}")
    
    cm = confusion_matrix(y_real, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Matriz de Confusión - {nombre_modelo}')
    plt.ylabel('Valor Real')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.show()
    
    return f1

# ==========================================
# 2. ENTRENAMIENTO DE MODELOS
# ==========================================

# --- Modelo 1: Regresión Logística ---
print("\nEntrenando Regresión Logística...")
modelo_lr = LogisticRegression(max_iter=1000)
modelo_lr.fit(X_train, y_train)
preds_lr = modelo_lr.predict(X_test)
probs_lr = modelo_lr.predict_proba(X_test)[:, 1]
resultados_f1['Regresión Logística'] = evaluar_y_graficar(y_test, preds_lr, probs_lr, "Regresión Logística")

# --- Modelo 2: Random Forest ---
print("\nEntrenando Random Forest...")
modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_rf.fit(X_train, y_train)
preds_rf = modelo_rf.predict(X_test)
probs_rf = modelo_rf.predict_proba(X_test)[:, 1]
resultados_f1['Random Forest'] = evaluar_y_graficar(y_test, preds_rf, probs_rf, "Random Forest")

# --- Modelo 3: XGBoost ---
print("\nEntrenando XGBoost...")
modelo_xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
modelo_xgb.fit(X_train.astype(float), y_train)
preds_xgb = modelo_xgb.predict(X_test.astype(float))
probs_xgb = modelo_xgb.predict_proba(X_test.astype(float))[:, 1]
resultados_f1['XGBoost'] = evaluar_y_graficar(y_test, preds_xgb, probs_xgb, "XGBoost")

# --- Modelo 4: Red Neuronal LSTM ---
print("\nEntrenando Red Neuronal LSTM...")
X_train_lstm = np.expand_dims(X_train.values.astype(float), axis=1)
X_test_lstm = np.expand_dims(X_test.values.astype(float), axis=1)

modelo_lstm = Sequential([
    LSTM(64, activation='relu', input_shape=(1, len(features))),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

modelo_lstm.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
modelo_lstm.fit(X_train_lstm, y_train, epochs=15, batch_size=32, verbose=0)

probs_lstm = modelo_lstm.predict(X_test_lstm).flatten()
preds_lstm = (probs_lstm > 0.5).astype(int)
resultados_f1['LSTM'] = evaluar_y_graficar(y_test, preds_lstm, probs_lstm, "LSTM")

# ==========================================
# 3. VISUALIZACIÓN COMPARATIVA FINAL
# ==========================================
print("\nGenerando comparativa final...")
plt.figure(figsize=(10, 6))
colores = ['skyblue', 'lightgreen', 'orange', 'salmon']
sns.barplot(x=list(resultados_f1.keys()), y=list(resultados_f1.values()), palette=colores)
plt.title('Comparativa de F1-Score por Modelo (Dataset Chihuahua)')
plt.ylabel('F1-Score (Precisión del pronóstico)')
plt.ylim(0, 1)

# Agregar etiquetas de valor sobre las barras
for i, v in enumerate(resultados_f1.values()):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')

plt.tight_layout()
plt.show()

# Importancia de variables para el reporte
plt.figure(figsize=(8, 5))
importancias = pd.Series(modelo_rf.feature_importances_, index=features).sort_values(ascending=False)
sns.barplot(x=importancias.values, y=importancias.index, palette='viridis')
plt.title('Variables que más influyen en la lluvia (Feature Importance)')
plt.tight_layout()
plt.show()

print("\n¡Proceso finalizado con éxito!")