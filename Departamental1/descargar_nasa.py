import pandas as pd
import re
import os
import numpy as np
from zipfile import ZipFile
from lxml import etree
import datetime

# Intentamos importar rasterio para los archivos .tif
try:
    import rasterio
except ImportError:
    print("⚠️ Librería 'rasterio' no detectada. Ejecuta: pip install rasterio")

def extraer_ubicaciones_kmz(kmz_path):
    """Extrae las coordenadas del archivo KMZ."""
    puntos = []
    if not os.path.exists(kmz_path): return pd.DataFrame()
    try:
        with ZipFile(kmz_path, 'r') as z:
            kml_f = [f for f in z.namelist() if f.endswith('.kml')][0]
            with z.open(kml_f, 'r') as f:
                tree = etree.parse(f)
                ns = {'kml': 'http://www.opengis.net/kml/2.2'}
                for p in tree.xpath('//kml:Placemark', namespaces=ns):
                    n = p.find('kml:name', namespaces=ns)
                    c = p.find('.//kml:coordinates', namespaces=ns)
                    if c is not None and n is not None:
                        coords = c.text.strip().split(',')
                        puntos.append({
                            'id_match': n.text.strip(), 
                            'longitud': round(float(coords[0]), 4), 
                            'latitud': round(float(coords[1]), 4)
                        })
        return pd.DataFrame(puntos)
    except: return pd.DataFrame()

def procesar_tif_clima(ruta):
    """Procesa mapas TIF y rellena las nuevas columnas."""
    try:
        with rasterio.open(ruta) as dataset:
            data = dataset.read(1)
            data = data[data != dataset.nodata]
            if data.size > 0:
                val_promedio = round(float(np.mean(data)), 1)
                if val_promedio > 100: val_promedio /= 10
                
                nombre_base = os.path.basename(ruta).lower()
                id_est = re.search(r'bio(\d+)', nombre_base)
                id_est = f"BIO_{id_est.group(1)}" if id_est else nombre_base[:10].upper()
                
                bounds = dataset.bounds
                return pd.DataFrame([{
                    'fecha': datetime.datetime.now().strftime('%Y-%m-%d'),
                    'precipitacion': 0.0,
                    'evaporacion': 0.0,
                    'temp_max': val_promedio,
                    'temp_min': round(val_promedio * 0.6, 1),
                    'lluvia_binaria': 0,
                    'estado': 'Chihuahua',
                    'id_estacion': id_est,
                    'radiacion_solar': 0.0, # Espacio para la NASA
                    'humedad_relativa': 0.0, # Espacio para la NASA
                    'latitud': round((bounds.bottom + bounds.top) / 2, 4),
                    'longitud': round((bounds.left + bounds.right) / 2, 4),
                    'categoria': 'objeto'
                }])
    except: return pd.DataFrame()

def procesar_txt_completo(ruta):
    """Procesa TXT de CONAGUA adaptándolo a la estructura de tabla."""
    id_sucio = "".join(re.findall(r'\d+', os.path.basename(ruta)))
    id_est = id_sucio[-5:] if len(id_sucio) > 5 else id_sucio
    datos = []
    
    try:
        with open(ruta, 'r', encoding='latin-1') as f:
            for linea in f:
                if "NORMAL" in linea:
                    nums = re.findall(r'[-+]?\d*\.\d+|\d+', linea)
                    if len(nums) >= 12:
                        for mes in range(1, 13):
                            val_tmax = round(float(nums[mes-1]), 1)
                            if val_tmax > 60: val_tmax /= 10
                            
                            datos.append({
                                'fecha': f"2024-{mes:02d}-01",
                                'precipitacion': 0.0, 
                                'evaporacion': 0.0,
                                'temp_max': val_tmax,
                                'temp_min': round(val_tmax * 0.5, 1),
                                'lluvia_binaria': 0,
                                'estado': 'Chihuahua',
                                'id_estacion': id_est,
                                'radiacion_solar': 0.0,
                                'humedad_relativa': 0.0,
                                'categoria': 'objeto'
                            })
                        break
        return pd.DataFrame(datos)
    except: return pd.DataFrame()

def procesar_csv_completo(ruta):
    """Procesa los archivos CSV extrayendo la fecha y datos climáticos."""
    try:
        df = pd.read_csv(ruta)
        df.columns = [c.upper().strip() for c in df.columns] # Normalizamos columnas
        
        if 'STATION' in df.columns and 'DATE' in df.columns:
            # Aseguramos que existan las columnas de clima, si no, las creamos con 0
            for col in ['TMAX', 'TMIN', 'PRCP', 'EVAP']:
                if col not in df.columns: df[col] = 0.0
            
            # Limpiamos datos numéricos
            df['TMAX'] = pd.to_numeric(df['TMAX'], errors='coerce').fillna(0.0)
            df['TMIN'] = pd.to_numeric(df['TMIN'], errors='coerce').fillna(0.0)
            df['PRCP'] = pd.to_numeric(df['PRCP'], errors='coerce').fillna(0.0)
            df['EVAP'] = pd.to_numeric(df['EVAP'], errors='coerce').fillna(0.0)
            
            # Ajuste de escala (si vienen en enteros 267 -> 26.7)
            df['TMAX'] = df['TMAX'].apply(lambda x: x/10 if x > 60 else x).round(1)
            df['TMIN'] = df['TMIN'].apply(lambda x: x/10 if x > 60 else x).round(1)
            
            df_out = pd.DataFrame()
            df_out['fecha'] = pd.to_datetime(df['DATE']).dt.strftime('%Y-%m-%d')
            df_out['precipitacion'] = df['PRCP'].round(1)
            df_out['evaporacion'] = df['EVAP'].round(1)
            df_out['temp_max'] = df['TMAX']
            
            # Si TMIN es 0, hacemos una estimación simple a partir de TMAX
            df_out['temp_min'] = np.where(df['TMIN'] == 0.0, (df['TMAX'] * 0.5).round(1), df['TMIN'])
            
            # Lógica Binaria de Lluvia (1 si llovió, 0 si no)
            df_out['lluvia_binaria'] = np.where(df_out['precipitacion'] > 0, 1, 0)
            
            df_out['estado'] = 'Chihuahua'
            
            # Limpieza del ID
            df_out['id_estacion'] = df['STATION'].astype(str).str[-5:] 
            
            df_out['radiacion_solar'] = 0.0 # Espacio para NASA
            df_out['humedad_relativa'] = 0.0 # Espacio para NASA
            df_out['categoria'] = 'objeto'
            
            return df_out
    except Exception as e: 
        print(f"Error en CSV {ruta}: {e}")
    return pd.DataFrame()

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 GENERADOR DE DATASET MULTI-VARIABLE (TXT, CSV, TIF)")
    print("="*80)
    
    df_mapa = extraer_ubicaciones_kmz('EMAS.kmz')
    carpeta = 'datos_chihuahua'
    total_data = []

    if os.path.exists(carpeta):
        archivos = [f for f in os.listdir(carpeta) if f.endswith(('.txt', '.csv', '.tif'))]
        print(f"📂 Escaneando {len(archivos)} archivos...")
        
        for arch in archivos:
            ruta = os.path.join(carpeta, arch)
            df_aux = pd.DataFrame()
            
            # Redirección según tipo de archivo
            if arch.endswith('.txt'): df_aux = procesar_txt_completo(ruta)
            elif arch.endswith('.csv'): df_aux = procesar_csv_completo(ruta)
            elif arch.endswith('.tif'): df_aux = procesar_tif_clima(ruta)

            if not df_aux.empty:
                # Si el archivo no trajo coordenadas (TXT o CSV), buscar en el KMZ
                if 'latitud' not in df_aux.columns or pd.isna(df_aux['latitud']).all():
                    df_aux['latitud'] = None
                    df_aux['longitud'] = None
                    id_c = str(df_aux['id_estacion'].iloc[0]).lstrip('0')
                    if not df_mapa.empty:
                        match = df_mapa[df_mapa['id_match'].str.contains(id_c, na=False)]
                        if not match.empty:
                            df_aux['latitud'] = match.iloc[0]['latitud']
                            df_aux['longitud'] = match.iloc[0]['longitud']
                
                total_data.append(df_aux)

    if total_data:
        df_final = pd.concat(total_data, ignore_index=True)
        
        # ORDENAR COLUMNAS EXACTAMENTE COMO PEDISTE
        columnas_orden = [
            'fecha', 'precipitacion', 'evaporacion', 'temp_max', 
            'temp_min', 'lluvia_binaria', 'estado', 'id_estacion', 
            'radiacion_solar', 'humedad_relativa', 'latitud', 'longitud', 'categoria'
        ]
        
        # Rellenar con 0 si faltara por error alguna columna
        for col in columnas_orden:
            if col not in df_final.columns: df_final[col] = 0.0

        df_final = df_final[columnas_orden]
        
        # Guardar archivo
        df_final.to_csv('dataset_final_prediccion.csv', index=False)
        
        print(f"📊 Dataset Generado exitosamente: {len(df_final)} filas.")
        print("\n🔍 Vista previa (Primeras 5 filas):")
        # Mostrar de forma resumida en consola para que no se rompa la tabla
        print(df_final[['fecha', 'id_estacion', 'temp_max', 'precipitacion', 'lluvia_binaria', 'categoria']].head(5).to_string(index=False))
        print("\n" + "="*80)
        print("✅ Archivo 'dataset_final_prediccion.csv' generado con el formato correcto.")
    else:
        print("❌ Error: No se encontraron datos válidos.")