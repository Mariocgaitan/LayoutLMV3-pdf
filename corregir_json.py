import json

# Cargar el dataset JSON correctamente
with open("datasetlab_entrenamiento.json", "r", encoding="utf-8") as f:
    datos = json.load(f)

# Verifica que el JSON no sea una lista dentro de otra lista
if isinstance(datos, list) and isinstance(datos[0], list):
    print("⚠️ El JSON contiene listas dentro de listas. Corrigiendo...")
    datos = [item for sublist in datos for item in sublist]  # Aplanar lista

print(f"📌 Total de elementos en el dataset: {len(datos)}")
#print(f"Ejemplo de datos: {datos[0]}")