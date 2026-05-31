import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os
from os import system

system("cls")

# Obtener el directorio del script actual
script_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'

# Definir la ruta del archivo combinado
ruta_base_datos = os.path.join(script_dir, 'inflation_data.xlsx')

# Leer todas las hojas en un diccionario de DataFrames
data_dict = pd.read_excel(ruta_base_datos, sheet_name=None)

# Diccionario de hojas y sus respectivas columnas
hojas_columnas = {
    'LogSUPERGAS': 'LnSUPERGAS',
    'LogSUPER95': 'LnSUPER95',
    'LogTCcompra': 'LnTCcompra',
    'LogTCventa': 'LnTCventa',
    'LogIPC': 'LnIPC',
    'LogISR': 'LnISR',
    'LogIPP': 'LnIPP',
    'Inflacion': 'inflation'
}

# Inicializar el DataFrame combinado
data = None

# Combinar los datos de todas las hojas
for nombre_hoja, nombre_columna in hojas_columnas.items():
    df = data_dict[nombre_hoja]
    
    # Asegurarse de que la columna 'date' esté presente
    if 'date' not in df.columns:
        raise ValueError(f"La hoja {nombre_hoja} no tiene una columna llamada 'date'")
    
    # Convertir la columna 'date' al tipo datetime
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    
    # Verificar si hay valores nulos después de la conversión y eliminarlos
    if df['date'].isnull().any():
        print(f"Advertencia: Se encontraron fechas nulas en la hoja {nombre_hoja} después de la conversión")
        df = df.dropna(subset=['date'])
    
    # Renombrar la columna de interés para evitar conflictos al hacer el merge
    df = df.rename(columns={nombre_columna: nombre_columna})
    
    # Combinar los datos de cada hoja en un único DataFrame
    if data is None:
        data = df
    else:
        data = data.merge(df, on='date', how='outer')

# Verificar las primeras filas del dataframe combinado
print("Primeras filas del dataframe combinado:")
print(data.head())

# Verificar el número de filas antes de crear características de retraso
print(f"Número de observaciones antes de crear características de retraso: {len(data)}")

# Verificar la presencia de la columna de inflación
if 'inflation' not in data.columns:
    raise ValueError("La columna 'inflation' no está presente en los datos combinados")

# Crear características de retraso para la columna de inflación
for lag in range(1, 13):
    data[f'inflation_lag_{lag}'] = data['inflation'].shift(lag)

# Verificar cuántos valores NaN se introdujeron
n_nan = data.isna().sum().sum()
print(f"Número total de valores NaN introducidos: {n_nan}")

# Eliminar filas con valores nulos
data.dropna(inplace=True)

# Verificar el número de filas después de crear características de retraso
print(f"Número de observaciones después de crear características de retraso: {len(data)}")

# Si no hay suficientes datos, lanzar un error
if len(data) < 5:  # Ajusta este número según tus necesidades mínimas
    raise ValueError("No hay suficientes datos después de crear las características de retraso")

# Definir variables X e y
X = data.drop(columns=['inflation', 'date'])  # Eliminamos la columna 'date' de X
y = data['inflation']

# Verificar la longitud de X e y después de crear características de retraso
print(f"Número de observaciones después de crear características de retraso y eliminación de nulos: {len(X)}")

# Verificar las primeras filas de X e y
print("Primeras filas de X:")
print(X.head())
print("Primeras filas de y:")
print(y.head())

# Dividir en conjunto de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, shuffle=False)

# Verificar si hay valores nulos en los conjuntos de entrenamiento y prueba
if X_train.isnull().any().any() or y_train.isnull().any() or X_test.isnull().any().any() or y_test.isnull().any():
    raise ValueError("Hay valores nulos en los conjuntos de entrenamiento o prueba")

# Verificar tipos de datos
print("Tipos de datos en X_train:")
print(X_train.dtypes)
print("Tipos de datos en y_train:")
print(y_train.dtypes)

# Entrenar el modelo
model = RandomForestRegressor(n_estimators=300, max_depth=20, max_features='sqrt')
model.fit(X_train, y_train)

# Hacer predicciones en el conjunto de prueba
y_pred = model.predict(X_test)

# Calcular el MSE y R^2 en el conjunto de prueba
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R^2 Score: {r2}")

# Hacer predicciones futuras
future_dates = pd.date_range(start='2024-07-01', periods=30, freq='M')
future_data = []

last_known_data = X.iloc[-1].values.reshape(1, -1)

for date in future_dates:
    prediction = model.predict(last_known_data)
    future_data.append(prediction[0])

    # Actualizar last_known_data con la nueva predicción
    last_known_data = np.roll(last_known_data, shift=-1)
    last_known_data[0, -1] = prediction

# Mostrar las predicciones futuras
predicciones_futuras = pd.DataFrame({
    'date': future_dates,
    'predicted_inflation': future_data
})

print(predicciones_futuras)

# Graficar los resultados
plt.figure(figsize=(10, 6))
plt.plot(data['date'], data['inflation'], label='Inflation Real', color='blue')
plt.plot(data.iloc[len(data)-len(y_test):]['date'], y_test, label='Inflation Test', color='green')
plt.plot(data.iloc[len(data)-len(y_test):]['date'], y_pred, label='Inflation Predicted', color='red')
plt.plot(predicciones_futuras['date'], predicciones_futuras['predicted_inflation'], label='Future Predictions', color='orange')
plt.xlabel('Date')
plt.ylabel('Inflation')
plt.title('Predicción de la Inflación')
plt.legend()
plt.grid(True)
plt.show()
