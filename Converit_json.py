import os
import json
from transformers import LayoutLMv3Processor
from PIL import Image
import torch  # Asegúrate de importar torch para convertir los tensores a listas

# Cargar el procesador LayoutLMv3
processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")

def cargar_datos(carpeta):
    """Cargar los datos de cada subcarpeta de manera recursiva"""
    datos = []

    # Recorrer todas las carpetas y subcarpetas
    for categoria_path, subcarpetas, archivos in os.walk(carpeta):
        # Buscar archivos .txt dentro de cada subcarpeta
        for archivo in archivos:
            if archivo.endswith(".txt"):
                txt_path = os.path.join(categoria_path, archivo)
                img_path = txt_path.replace(".txt", ".jpg")  # Imágenes corresponden con el mismo nombre de archivo .txt
                
                if os.path.exists(img_path):  # Verifica si la imagen existe
                    print(f"Procesando: {txt_path} y {img_path}")  # Depuración
                    
                    # Leer el texto del archivo .txt
                    with open(txt_path, "r", encoding="utf-8") as f:
                        texto = f.read()
                    
                    # Cargar la imagen
                    img = Image.open(img_path)

                    # Procesar los datos con LayoutLMv3Processor
                    encoding = processor(images=img, text=texto, return_tensors="pt")

                    # Asegurarse de que los tensores sean listas de Python para poder serializarlos en JSON
                    encoding = {key: value.tolist() if isinstance(value, torch.Tensor) else value for key, value in encoding.items()}
                    
                    # Etiquetar con la categoría (nombre de la carpeta principal)
                    categoria = os.path.basename(categoria_path)  # El nombre de la carpeta actual como categoría
                    encoding["label"] = categoria

                    # Añadir los datos procesados a la lista
                    datos.append(encoding)
                else:
                    print(f"Imagen no encontrada para: {txt_path}")  # Depuración

    return datos

# Directorio donde se encuentran los PDFs y subcarpetas con imágenes y textos
base_path = r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Documentos\Pdf_procesados - Copy (2)"

# Cargar los datos desde las carpetas
datos_entrenamiento = cargar_datos(base_path)

# Verificar que los datos no estén vacíos
print(f"Datos procesados: {len(datos_entrenamiento)} elementos.")

# Guardar los datos como JSON
if datos_entrenamiento:
    with open("dataset_entrenamiento.json", "w", encoding="utf-8") as f:
        json.dump(datos_entrenamiento, f, ensure_ascii=False, indent=4)
    print("✅ JSON creado y guardado como 'dataset_entrenamiento.json'.")
else:
    print("⚠️ No se encontraron datos para guardar.")
