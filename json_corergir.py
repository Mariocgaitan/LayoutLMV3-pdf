#json bueno
import os
import json
from transformers import LayoutLMv3Processor
from PIL import Image

# Cargar el procesador LayoutLMv3
processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")

# Definir el mapeo de etiquetas
label_mapping = {
    "ACTANAC": 0,
    "AVPRIVACIDAD": 1,
    "CONBECARIO": 2,
    "CONPLANTA": 3
}

def cargar_datos(carpeta_principal):
    """Cargar los datos de cada categoría correctamente"""
    datos = []

    for categoria in os.listdir(carpeta_principal):  # Recorremos las carpetas de categorías
        categoria_path = os.path.join(carpeta_principal, categoria)

        if not os.path.isdir(categoria_path):  # Ignorar archivos sueltos
            continue

        label_id = label_mapping.get(categoria, -1)  # Obtener la etiqueta
        if label_id == -1:
            print(f"⚠️ Categoría desconocida: {categoria}, omitiendo...")
            continue  # Omitir categorías no reconocidas

        for subcarpeta in os.listdir(categoria_path):  # Recorremos las subcarpetas dentro de cada categoría
            subcarpeta_path = os.path.join(categoria_path, subcarpeta)

            if not os.path.isdir(subcarpeta_path):  # Asegurar que sea una carpeta
                continue

            for archivo in os.listdir(subcarpeta_path):
                if archivo.endswith(".txt"):
                    txt_path = os.path.join(subcarpeta_path, archivo)
                    img_path = txt_path.replace(".txt", ".jpg")  # Suponemos que la imagen tiene el mismo nombre

                    if os.path.exists(img_path):  # Verifica si la imagen existe
                        print(f"Procesando: {txt_path} y {img_path}")  # Depuración

                        # Leer el texto del archivo .txt
                        with open(txt_path, "r", encoding="utf-8") as f:
                            texto = f.read()

                        # Cargar la imagen
                        img = Image.open(img_path)

                        # Procesar los datos con LayoutLMv3Processor
                        encoding = processor(images=img, text=texto, return_tensors="pt")

                        # Crear el diccionario con los datos del ejemplo
                        example = {
                            "input_ids": encoding["input_ids"].squeeze().tolist(),
                            "bbox": encoding["bbox"].squeeze().tolist(),
                            "pixel_values": encoding["pixel_values"].squeeze().tolist(),
                            "label": label_id,  # Asignar el ID correcto
                            "imagen": img_path,  # Ruta de la imagen
                            "texto": texto  # Texto extraído
                        }

                        datos.append(example)
                    else:
                        print(f"⚠️ Imagen no encontrada para: {txt_path}")  # Depuración

    return datos

# Ruta principal donde están las carpetas de categorías
base_path = r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Documentos\Pdf_procesados - Copy (2)"

# Cargar los datos correctamente
datos_entrenamiento = cargar_datos(base_path)

# Verificar que los datos no estén vacíos
print(f"📂 Datos procesados: {len(datos_entrenamiento)} elementos.")

# Guardar los datos como JSON
if datos_entrenamiento:
    with open("datasetjs_entrenamiento.json", "w", encoding="utf-8") as f:
        json.dump(datos_entrenamiento, f, ensure_ascii=False, indent=4)
    print("✅ JSON creado y guardado como 'dataset_entrenamiento.json'.")
else:
    print("⚠️ No se encontraron datos para guardar.")

