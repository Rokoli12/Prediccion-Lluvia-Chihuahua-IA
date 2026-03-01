#  Predicción de Lluvias con Inteligencia Artificial
## Proyecto Final - Caso Chihuahua

Este proyecto usa "cerebros electrónicos" (IA) para aprender cuándo va a llover en Chihuahua. Juntamos información de la NASA, el Gobierno y CONAGUA para que la computadora aprenda solita.

###  ¿Cómo está organizado?
Dividimos los datos en tres grupos para que sea más fácil de entender:
* **Humano:** Datos sobre la contaminación de las ciudades.
* **Animal:** Datos naturales como la temperatura y la lluvia del SMN.
* **Objeto:** Datos de satélites sobre la fuerza del sol (Radiación Solar).

###  ¿Qué usamos?
* **Python:** El lenguaje de programación.
* **Modelos de IA:** Probamos 4 diferentes (Regresión Logística, Random Forest, XGBoost y Redes Neuronales LSTM) para ver cuál es más inteligente.

###  Archivos principales
* `main.py`: Limpia los datos y los deja listos para la IA.
* `entrenamiento.py`: Entrena a la IA y saca las gráficas de resultados.

###  Resultados
El modelo que mejor funcionó fue XGBoost  . Descubrimos que la temperatura y la radiación solar son las que más ayudan a predecir la lluvia.
