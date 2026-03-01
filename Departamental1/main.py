import pandas as pd
import numpy as np
import os
import re
from sklearn.preprocessing import MinMaxScaler

# --- CONFIGURACIÓN DE RUTAS ---
RUTA_CSV = 'CrudoCSV'
RUTA_TXT = 'CrudoTXT'

def limpiar_basura(v):
    if pd.isna(v) or v == '': return 0.0
    try:
        s = re.sub(r'[^\d\.\-]', '', str(v))
        n = float(s)
        return 0.0 if (n <= -99.0 or n >= 9999) else n
    except: return 0.0

def obtener_temporada(fecha):
    try:
        mes = fecha.month
        if mes in [3, 4, 5]: return 'Primavera'
        if mes in [6, 7, 8]: return 'Verano'
        if mes in [9, 10, 11]: return 'Otoño'
        return 'Invierno'
    except: return 'Desconocido'

# --- 1. EXTRACCIÓN ANIMAL (TXT) ---
def extraer_animal():
    datos = []
    if not os.path.exists(RUTA_TXT): return pd.DataFrame()
    for archivo in os.listdir(RUTA_TXT):
        if not archivo.endswith('.txt'): continue
        try:
            with open(os.path.join(RUTA_TXT, archivo), 'r', encoding='latin-1') as f:
                c = f.read()
            if "CHIHUAHUA" in c.upper():
                bloques = {'temp_max': "TEMPERATURA MÁXIMA", 'precipitacion': "PRECIPITACIÓN"}
                for col, key in bloques.items():
                    if key in c:
                        tabla = c.split(key)[-1].split("VALORES EXTREMOS")[0]
                        for lin in tabla.strip().split('\n'):
                            p = lin.split()
                            if len(p) >= 10:
                                mes_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
                                if p[0] in mes_map:
                                    datos.append({
                                        'fecha': pd.to_datetime(f"{p[2]}-{mes_map[p[0]]}-01", errors='coerce'),
                                        'categoria': 'animal', 'id_estacion': archivo,
                                        col: limpiar_basura(p[-2])
                                    })
        except: continue
    return pd.DataFrame(datos) if datos else pd.DataFrame(columns=['fecha', 'categoria', 'id_estacion'])

# --- 2. EXTRACCIÓN OBJETO Y HUMANO (CSV) ---
def extraer_csv():
    lista = []
    if not os.path.exists(RUTA_CSV): return pd.DataFrame()
    for archivo in os.listdir(RUTA_CSV):
        ruta = os.path.join(RUTA_CSV, archivo)
        nom = archivo.upper()
        try:
            if "POWER" in nom or "RADIACION" in nom:
                skip = 0
                with open(ruta, 'r', encoding='latin-1') as f:
                    for i, line in enumerate(f):
                        if "-END HEADER-" in line: skip = i + 1; break
                df = pd.read_csv(ruta, skiprows=skip)
            else:
                df = pd.read_csv(ruta, encoding='latin-1', low_memory=False)
            
            df.columns = [str(c).strip().upper() for c in df.columns]
            
            # Filtro regional
            col_edo = next((c for c in df.columns if any(x in c for x in ['ESTADO','ENTIDAD','NAME'])), None)
            if col_edo:
                df = df[df[col_edo].astype(str).str.contains("CHIHUAHUA|PRESIDIO|72104", case=False, na=False)].copy()
            
            if df.empty: continue

            temp = pd.DataFrame()
            # Lógica de fecha mejorada
            if 'DATE' in df.columns:
                temp['fecha'] = pd.to_datetime(df['DATE'], errors='coerce')
            elif 'YEAR' in df.columns:
                # Manejo de columnas dinámicas para MO/MM y DY/DD
                m = df['MO'] if 'MO' in df.columns else (df['MM'] if 'MM' in df.columns else 1)
                d = df['DY'] if 'DY' in df.columns else (df['DD'] if 'DD' in df.columns else 1)
                temp['fecha'] = pd.to_datetime(pd.DataFrame({'year': df['YEAR'], 'month': m, 'day': d}), errors='coerce')
            else:
                continue

            temp['precipitacion'] = df['PRCP'].apply(limpiar_basura) if 'PRCP' in df.columns else 0.0
            temp['temp_max'] = df['MAX'].apply(limpiar_basura) if 'MAX' in df.columns else (df['T2M_MAX'].apply(limpiar_basura) if 'T2M_MAX' in df.columns else 0.0)
            temp['radiacion_solar'] = df['ALLSKY_SFC_SW_DWN'].apply(limpiar_basura) if 'ALLSKY_SFC_SW_DWN' in df.columns else 0.0
            temp['categoria'] = 'humano' if ("EMISIONES" in nom or "INEM" in nom) else 'objeto'
            temp['id_estacion'] = archivo
            lista.append(temp)
        except: continue
    return pd.concat(lista, ignore_index=True) if lista else pd.DataFrame(columns=['fecha', 'categoria', 'id_estacion'])

# --- 3. PROCESAMIENTO Y NORMALIZACIÓN ---
def normalizar_dataset():
    print(">>> Iniciando extracción masiva...")
    df_animal = extraer_animal()
    df_csv = extraer_csv()
    
    # Unir solo si hay datos
    if df_animal.empty and df_csv.empty:
        print("ERROR: No se encontraron datos en las carpetas especificados.")
        return

    df = pd.concat([df_animal, df_csv], ignore_index=True)
    
    # Verificar si la columna fecha existe antes de limpiar
    if 'fecha' not in df.columns:
        print("ERROR: La columna 'fecha' no se pudo generar.")
        return

    df = df.dropna(subset=['fecha']).copy()
    df = df.fillna(0)
    
    # Feature Engineering
    df['temporada'] = df['fecha'].apply(obtener_temporada)
    df['lluvia_binaria'] = (df['precipitacion'] > 0.1).astype(int)
    
    # --- NORMALIZACIÓN ---
    scaler = MinMaxScaler()
    cols_a_normalizar = ['precipitacion', 'temp_max', 'radiacion_solar']
    
    # Asegurar que las columnas existan antes de normalizar
    for c in cols_a_normalizar:
        if c not in df.columns: df[c] = 0.0

    df[[f'{c}_norm' for c in cols_a_normalizar]] = scaler.fit_transform(df[cols_a_normalizar])
    
    columnas_finales = [
        'fecha', 'temporada', 'categoria', 'id_estacion',
        'precipitacion_norm', 'temp_max_norm', 'radiacion_solar_norm',
        'lluvia_binaria'
    ]
    
    df_final = df[columnas_finales].sort_values(by='fecha')
    df_final.to_csv('dataset_chihuahua_ia_normalizado.csv', index=False)
    
    print(f"\nÉXITO: Se generaron {len(df_final)} registros normalizados.")
    print(df_final.head())

if __name__ == "__main__":
    normalizar_dataset()