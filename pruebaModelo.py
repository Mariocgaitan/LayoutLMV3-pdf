from transformers import LayoutLMv3Processor, LayoutLMv3ForSequenceClassification
import torch
from PIL import Image
import pdf2image  # Para convertir PDFs a imágenes
import json
import pytesseract
import torch.nn.functional as F
import os

# Ruta donde guardaste el modelo y el processor
ruta_modelo = r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\mejor_modelo"

# Cargar modelo y processor
modelo = LayoutLMv3ForSequenceClassification.from_pretrained(ruta_modelo)
processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")

# Enviar modelo a GPU si está disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelo.to(device)
modelo.eval()  # Modo de evaluación

def convertir_pdf_a_imagenes(pdf_path):
    """
    Convierte un PDF en una lista de imágenes (una por página).
    """
    imagenes = pdf2image.convert_from_path(pdf_path)
    return imagenes

def extraer_texto_de_imagen(imagen):
    """
    Extrae texto de una imagen usando OCR (pytesseract).
    """
    texto = pytesseract.image_to_string(imagen)
    return texto

def guardar_imagenes_como_pdf(imagenes, output_path):
    """
    Guarda una lista de imágenes como un único PDF.
    """
    imagenes[0].save(output_path, save_all=True, append_images=imagenes[1:])

def clasificar_documento(pdf_path, label_mapping, output_dir):
    """
    Clasifica un PDF en una de las categorías del modelo y guarda las páginas clasificadas en PDFs separados.
    """
    imagenes = convertir_pdf_a_imagenes(pdf_path)
    resultados = {categoria: [] for categoria in label_mapping.keys()}

    for i, imagen in enumerate(imagenes):
        texto = extraer_texto_de_imagen(imagen)  # Extraer texto de la imagen

        # Procesar con LayoutLMv3
        encoding = processor(images=imagen, text=texto, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
        encoding = {k: v.to(device) for k, v in encoding.items()}  # Enviar a GPU si está disponible

        # Hacer la predicción
        with torch.no_grad():
            outputs = modelo(**encoding)
        
        logits = outputs.logits
        prediccion = torch.argmax(logits, dim=-1).item()  # Obtener la etiqueta predicha
        
        # Obtener la categoría correspondiente
        categoria_predicha = [k for k, v in label_mapping.items() if v == prediccion][0]

        resultados[categoria_predicha].append(imagen)

        logits = outputs.logits
        probabilidades = F.softmax(logits, dim=-1)  # Convertimos logits a probabilidades
        print(f"Probabilidades por categoría: {probabilidades.tolist()}")

    # Guardar las imágenes clasificadas en PDFs separados
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for categoria, imagenes in resultados.items():
        if imagenes:
            output_path = os.path.join(output_dir, f"{categoria}.pdf")
            guardar_imagenes_como_pdf(imagenes, output_path)

    return resultados

def procesar_carpeta_principal(carpeta_principal, label_mapping):
    """
    Procesa cada subcarpeta en la carpeta principal, clasificando los PDFs y guardando los resultados en una carpeta "Separados".
    """
    for subcarpeta in os.listdir(carpeta_principal):
        subcarpeta_path = os.path.join(carpeta_principal, subcarpeta)
        if os.path.isdir(subcarpeta_path):
            output_dir = os.path.join(subcarpeta_path, "Separados")
            for archivo in os.listdir(subcarpeta_path):
                if archivo.endswith(".pdf"):
                    pdf_path = os.path.join(subcarpeta_path, archivo)
                    clasificar_documento(pdf_path, label_mapping, output_dir)

label_mapping = {
    "ACTANAC": 0,
    "AVPRIVACIDAD": 1,
    "CONBECARIO": 2,
    "CONPLANTA": 3
}

carpeta_principal = r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Prueba_output\Separar - Copy"
procesar_carpeta_principal(carpeta_principal, label_mapping)