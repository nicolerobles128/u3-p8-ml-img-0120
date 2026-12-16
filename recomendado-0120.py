import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Nicole Robles NC = 0120
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Simulamos datos de 12 estaciones urbanas de monitoreo ambiental
# Ejercicio No 49: Monitoreo de calidad del aire en estaciones urbanas
datos_aire = {
    "Estacion_ID": [f"AIR-{i:03d}" for i in range(1, 13)],
    "Particulas_PM25": [ 10, 12, 9, 14, 145,165,150,180,48,55,45,52, ],
    "Nivel_CO2_ppm": [390,405,385,410,950,1100,980,1150,560, 600, 540,580,],
    "Zona_Urbana": ["Parque Natural","Bosque","Reserva","Parque Natural","Zona Industrial","Fundidora","Corredor Pesado","Zona Industrial","Centro Urbano","Avenida Principal","Comercial","Centro Urbano",],
}

df = pd.DataFrame(datos_aire)
df.to_csv("datos/calidad_aire_estaciones.csv", index=False)

print("--- DATOS ORIGINALES DE ESTACIONES ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Particulas_PM25", "Nivel_CO2_ppm"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de calidad del aire
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada estación a un grupo
df["Segmento_Raw"] = modelo_kmeans.fit_predict(X_escalado)

# Ordenamos los segmentos de menor a mayor contaminación promedio (0 = Limpio, 1 = Moderado, 2 = Crítico)
orden_contaminacion = (
    df.groupby("Segmento_Raw")[["Particulas_PM25", "Nivel_CO2_ppm"]]
    .mean()
    .mean(axis=1)
    .sort_values()
    .index.tolist()
)
mapa_orden = {
    cluster_id: idx for idx, cluster_id in enumerate(orden_contaminacion)
}
df["Segmento"] = df["Segmento_Raw"].map(mapa_orden)

print("\n--- ESTACIONES AGRUPADAS POR EL MODELO ---")
print(
    df[[
        "Estacion_ID",
        "Zona_Urbana",
        "Particulas_PM25",
        "Nivel_CO2_ppm",
        "Segmento",
    ]]
)

# Diccionario de acciones estratégicas por segmento detectado
catalogo_acciones = {
    0: "Aire Limpio: Mantener monitoreo rutinario y promover áreas verdes",
    1: (
        "Calidad Moderada: Emitir aviso preventivo a grupos sensibles y regular"
        " tráfico"
    ),
    2: (
        "Alerta Ambiental Crítica: Activar contingencia, restringir emisiones"
        " industriales y alertar a la población"
    ),
}

# Mapeamos la acción según el segmento asignado
df["Accion_Recomendada"] = df["Segmento"].map(catalogo_acciones)

print("\n--- SISTEMA DE MONITOREO AMBIENTAL ACTIVO ---")
for _, fila in df.iterrows():
  print(
      f"Estación {fila['Estacion_ID']} ({fila['Zona_Urbana']} - Grupo"
      f" {fila['Segmento']}) -> Acción: {fila['Accion_Recomendada']}"
  )

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Nivel_CO2_ppm",
    y="Particulas_PM25",
    hue="Segmento",
    palette="viridis",
    s=150,
)

plt.title(
    "Segmentación de Estaciones por Calidad del Aire",
    fontsize=14,
)
plt.xlabel("Nivel de CO2 (ppm)", fontsize=11)
plt.ylabel("Partículas PM2.5 (µg/m³)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

print("Nicole Robles NC = 0120")