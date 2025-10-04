import os
import json
from transformers import LayoutLMv3Processor
from PIL import Image
import torch

# Cargar el procesador LayoutLMv3
processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")

def cargar_datos(carpeta):
    """Cargar los datos de cada subcarpeta de manera recursiva y asignar correctamente las categorías"""
    datos = []

    for categoria_path, subcarpetas, archivos in os.walk(carpeta):
        for archivo in archivos:
            if archivo.endswith(".txt"):
                txt_path = os.path.join(categoria_path, archivo)
                img_path = txt_path.replace(".txt", ".jpg")

                if os.path.exists(img_path):
                    with open(txt_path, "r", encoding="utf-8") as f:
                        texto = f.read()

                    img = Image.open(img_path)

                    encoding = processor(images=img, text=texto, return_tensors="pt")

                    # Asegurar que los tensores sean listas para el JSON
                    encoding = {key: value.tolist() if isinstance(value, torch.Tensor) else value for key, value in encoding.items()}

                    # Extraer la categoría correcta (el nombre de la carpeta principal)
                    categoria = os.path.basename(os.path.dirname(categoria_path))  # Sube un nivel en la jerarquía
                    encoding["label"] = categoria  # Asigna la categoría real

                    datos.append(encoding)

    return datos

# Directorio base donde se encuentran los documentos procesados
base_path = r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Documentos\Pdf_procesados - Copy"

# Cargar los datos desde las carpetas
datos_entrenamiento = cargar_datos(base_path)

# Guardar los datos corregidos en JSON
with open("datasetlab_entrenamiento.json", "w", encoding="utf-8") as f:
    json.dump(datos_entrenamiento, f, ensure_ascii=False, indent=4)

print("✅ JSON corregido y guardado como 'dataset_entrenamiento.json'.")
