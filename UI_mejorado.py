import streamlit as st
import os
import zipfile
import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForSequenceClassification
import pdf2image
import pytesseract
import torch.nn.functional as F
import pandas as pd
import tempfile
import concurrent.futures
import time
from PIL import Image
import shutil

# Configuración de la página
st.set_page_config(
    page_title="Sistema de Clasificación de Documentos",
    page_icon="📄",
    layout="wide"
)

# Sidebar para configuración
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2991/2991112.png", width=100)
    st.title("Configuración")
    
    # Opciones de procesamiento
    st.subheader("Opciones de procesamiento")
    use_gpu = st.checkbox("Usar GPU (si está disponible)", value=True)
    batch_size = st.slider("Tamaño del lote para procesamiento", 1, 10, 4)
    workers = st.slider("Número de trabajadores", 1, 8, 4)
    
    # Directorio de salida personalizable
    output_base_dir = st.text_input(
        "Directorio de salida", 
        value=r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Prueba_output\guardar_pdf"
    )
    
    st.subheader("Categorías de documentos")
    # Muestra las categorías de documentos
    categories = {
        "ACTANAC": "Actas de nacimiento",
        "AVPRIVACIDAD": "Avisos de privacidad",
        "CONBECARIO": "Contratos de becarios",
        "CONPLANTA": "Contratos de planta"
    }
    
    for code, desc in categories.items():
        st.write(f"**{code}**: {desc}")

# Carga del modelo (con caché para evitar recargas)
@st.cache_resource
def load_model():
    ruta_modelo = r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\mejor_modelo"
    modelo = LayoutLMv3ForSequenceClassification.from_pretrained(ruta_modelo)
    processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")
    
    device = torch.device("cuda" if torch.cuda.is_available() and use_gpu else "cpu")
    modelo.to(device)
    modelo.eval()
    
    return modelo, processor, device

# Funciones principales optimizadas
def convertir_pdf_a_imagenes(pdf_path):
    try:
        return pdf2image.convert_from_path(pdf_path)
    except Exception as e:
        st.error(f"Error al convertir el PDF {os.path.basename(pdf_path)}: {str(e)}")
        return []

def procesar_imagen(args):
    imagen, processor, device, modelo, label_mapping = args
    texto = pytesseract.image_to_string(imagen)
    
    encoding = processor(images=imagen, text=texto, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
    encoding = {k: v.to(device) for k, v in encoding.items()}
    
    with torch.no_grad():
        outputs = modelo(**encoding)
    
    logits = outputs.logits
    probs = F.softmax(logits, dim=-1)[0]
    prediccion = torch.argmax(logits, dim=-1).item()
    confianza = probs[prediccion].item()
    categoria_predicha = [k for k, v in label_mapping.items() if v == prediccion][0]
    
    return categoria_predicha, imagen, confianza

def guardar_imagenes_como_pdf(imagenes, output_path):
    if imagenes:
        imagenes[0].save(output_path, save_all=True, append_images=imagenes[1:])
        return True
    return False

def clasificar_documento(pdf_path, label_mapping, output_dir, modelo, processor, device):
    archivo_nombre = os.path.basename(pdf_path)
    imagenes = convertir_pdf_a_imagenes(pdf_path)
    
    if not imagenes:
        return {}, 0
    
    total_imagenes = len(imagenes)
    resultados = {categoria: [] for categoria in label_mapping.keys()}
    confidencias = {categoria: [] for categoria in label_mapping.keys()}
    
    # Procesamiento en paralelo de imágenes
    args_list = [(img, processor, device, modelo, label_mapping) for img in imagenes]
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for i, (categoria, imagen, confianza) in enumerate(executor.map(procesar_imagen, args_list)):
            resultados[categoria].append(imagen)
            confidencias[categoria].append(confianza)
            
            # Actualizar progreso
            progress = (i + 1) / total_imagenes
            progress_bar.progress(progress)
            status_text.text(f"Procesando {archivo_nombre}: {i+1}/{total_imagenes} imágenes")
    
    # Directamente guardar en la carpeta "Separados"
    separados_dir = os.path.join(output_dir, "Separados")
    os.makedirs(separados_dir, exist_ok=True)
    
    for categoria, imagenes_cat in resultados.items():
        if imagenes_cat:
            output_path = os.path.join(separados_dir, f"{categoria}.pdf")
            guardar_imagenes_como_pdf(imagenes_cat, output_path)
    
    # Limpiar progreso y texto de estado
    progress_bar.empty()
    status_text.empty()
    
    return {k: len(v) for k, v in resultados.items()}, total_imagenes

def procesar_carpeta_principal(carpeta_principal, label_mapping):
    modelo, processor, device = load_model()
    
    st.subheader("Procesamiento de archivos")
    col1, col2 = st.columns(2)
    
    # Crear un único directorio de salida principal (fuera de la estructura del ZIP)
    resultados_dir = os.path.join(os.path.dirname(carpeta_principal), "Clasificados")
    os.makedirs(resultados_dir, exist_ok=True)
    
    # Buscar todos los PDFs de manera recursiva
    archivos_pdf = []
    for root, _, files in os.walk(carpeta_principal):
        for file in files:
            if file.lower().endswith('.pdf'):
                archivos_pdf.append(os.path.join(root, file))
    
    if not archivos_pdf:
        st.warning("No se encontraron archivos PDF para procesar.")
        return {}, {}
    
    total_files = len(archivos_pdf)
    with col1:
        st.write(f"**Total de archivos PDF encontrados:** {total_files}")
    
    conteo_categoria = {categoria: 0 for categoria in label_mapping.keys()}
    resultados_por_archivo = {}
    
    # Barra de progreso general
    overall_progress = st.progress(0)
    tiempo_inicio = time.time()
    
    for idx, pdf_path in enumerate(archivos_pdf):
        # Usar el nombre del archivo como nombre de la carpeta de salida
        archivo_nombre = os.path.basename(pdf_path)
        nombre_base = os.path.splitext(archivo_nombre)[0]
        
        # Crear carpeta específica para este archivo en el directorio de resultados
        archivo_output_dir = os.path.join(resultados_dir, nombre_base)
        os.makedirs(archivo_output_dir, exist_ok=True)
        
        # Copiar el PDF original a la carpeta de salida
        shutil.copy2(pdf_path, os.path.join(archivo_output_dir, archivo_nombre))
        
        # Crear carpeta de separados dentro de la carpeta del archivo
        separados_dir = os.path.join(archivo_output_dir, "Separados")
        os.makedirs(separados_dir, exist_ok=True)
        
        with st.expander(f"Procesando: {archivo_nombre}", expanded=False):
            # Procesar el documento
            imagenes = convertir_pdf_a_imagenes(pdf_path)
            
            if not imagenes:
                st.error(f"No se pudo procesar el archivo: {archivo_nombre}")
                continue
                
            total_imagenes = len(imagenes)
            resultados = {categoria: [] for categoria in label_mapping.keys()}
            
            # Procesamiento en paralelo de imágenes
            args_list = [(img, processor, device, modelo, label_mapping) for img in imagenes]
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                for i, (categoria, imagen, confianza) in enumerate(executor.map(procesar_imagen, args_list)):
                    resultados[categoria].append(imagen)
                    
                    # Actualizar progreso
                    progress = (i + 1) / total_imagenes
                    progress_bar.progress(progress)
                    status_text.text(f"Procesando {archivo_nombre}: {i+1}/{total_imagenes} imágenes")
            
            # Guardar cada categoría como un PDF separado
            resultado_conteo = {}
            for categoria, imagenes_cat in resultados.items():
                if imagenes_cat:
                    output_path = os.path.join(separados_dir, f"{categoria}.pdf")
                    guardar_imagenes_como_pdf(imagenes_cat, output_path)
                    resultado_conteo[categoria] = len(imagenes_cat)
                    st.write(f"- {categoria}: {len(imagenes_cat)} páginas ({len(imagenes_cat)/total_imagenes*100:.1f}%)")
                else:
                    resultado_conteo[categoria] = 0
            
            # Limpiar progreso
            progress_bar.empty()
            status_text.empty()
            
            resultados_por_archivo[archivo_nombre] = resultado_conteo
            
            for categoria, count in resultado_conteo.items():
                conteo_categoria[categoria] += count
        
        # Actualizar progreso general y tiempo estimado
        progress = (idx + 1) / total_files
        overall_progress.progress(progress)
        
        tiempo_transcurrido = time.time() - tiempo_inicio
        tiempo_estimado = tiempo_transcurrido / (idx + 1) * (total_files - idx - 1)
        
        with col2:
            st.write(f"**Progreso:** {idx+1}/{total_files} archivos")
            st.write(f"**Tiempo estimado restante:** {tiempo_estimado/60:.1f} minutos")
    
    return conteo_categoria, resultados_por_archivo
# Interfaz principal
st.title("📄 Sistema de Clasificación de Documentos")

st.markdown("""
Este sistema permite clasificar automáticamente documentos PDF en diferentes categorías 
utilizando inteligencia artificial. El sistema analiza cada página del documento y la 
clasifica en una de las categorías configuradas.
""")

# Opciones de carga
upload_option = st.radio(
    "Selecciona el método de carga:",
    ["Archivo ZIP", "PDFs individuales", "Carpeta local"]
)

if upload_option == "Archivo ZIP":
    uploaded_folder = st.file_uploader("Sube tu carpeta comprimida (zip)", type="zip")
    
    if uploaded_folder:
        with st.spinner("Extrayendo archivos..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp_file:
                tmp_file.write(uploaded_folder.read())
                tmp_zip_path = tmp_file.name
            
            # Usar directorio base para extracción
            extract_path = os.path.join(output_base_dir, "archivos_temporales")
            os.makedirs(extract_path, exist_ok=True)
            
            with zipfile.ZipFile(tmp_zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_path)
            
            os.unlink(tmp_zip_path)  # Borrar archivo temporal
        
        st.success(f"Archivo extraído con éxito")
        
        label_mapping = {
            "ACTANAC": 0,
            "AVPRIVACIDAD": 1,
            "CONBECARIO": 2,
            "CONPLANTA": 3
        }
        
        if os.listdir(extract_path):
            if st.button("Iniciar clasificación", type="primary"):
                with st.spinner("Procesando documentos..."):
                    conteo_resultados, resultados_detallados = procesar_carpeta_principal(extract_path, label_mapping)
                    
                    # Mostrar resumen
                    st.success("Clasificación completada con éxito! 🎉")
                    st.subheader("Resumen de clasificación")
                    
                    # Gráfico mejorado
                    df_resultados = pd.DataFrame(list(conteo_resultados.items()), columns=["Categoría", "Cantidad"])
                    
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.bar_chart(df_resultados.set_index("Categoría"))
                    
                    with col2:
                        total = sum(conteo_resultados.values())
                        st.metric("Total de páginas procesadas", total)
                        for cat, count in conteo_resultados.items():
                            if total > 0:
                                st.metric(cat, f"{count} ({count/total*100:.1f}%)")
                    
                    # Ruta a los resultados
                    st.subheader("Documentos clasificados")
                    clasificados_dir = os.path.join(os.path.dirname(extract_path), "Clasificados")
                    st.info(f"Los documentos clasificados se han guardado en: {clasificados_dir}")
                    
                    # Botón para abrir la carpeta de resultados
                    if st.button("Abrir carpeta de resultados"):
                        os.startfile(clasificados_dir)


elif upload_option == "PDFs individuales":
    uploaded_pdfs = st.file_uploader("Sube tus archivos PDF", type="pdf", accept_multiple_files=True)
    
    if uploaded_pdfs:
        temp_dir = os.path.join(output_base_dir, "pdfs_subidos")
        os.makedirs(temp_dir, exist_ok=True)
        
        for uploaded_pdf in uploaded_pdfs:
            with open(os.path.join(temp_dir, uploaded_pdf.name), "wb") as f:
                f.write(uploaded_pdf.read())
        
        st.success(f"Se han subido {len(uploaded_pdfs)} archivos PDF")
        
        label_mapping = {
            "ACTANAC": 0,
            "AVPRIVACIDAD": 1,
            "CONBECARIO": 2,
            "CONPLANTA": 3
        }
        
        if st.button("Iniciar clasificación", type="primary"):
            with st.spinner("Procesando documentos..."):
                conteo_resultados, resultados_detallados = procesar_carpeta_principal(temp_dir, label_mapping)
                
                # Similar a la opción ZIP - mostrar resultados
                st.success("Clasificación completada con éxito! 🎉")
                st.subheader("Resumen de clasificación")
                
                df_resultados = pd.DataFrame(list(conteo_resultados.items()), columns=["Categoría", "Cantidad"])
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.bar_chart(df_resultados.set_index("Categoría"))
                
                with col2:
                    total = sum(conteo_resultados.values())
                    st.metric("Total de páginas procesadas", total)
                    for cat, count in conteo_resultados.items():
                        if total > 0:
                            st.metric(cat, f"{count} ({count/total*100:.1f}%)")
                
                st.info(f"Los documentos clasificados se han guardado en: {os.path.join(temp_dir, 'Clasificados')}")
                if st.button("Abrir carpeta de resultados"):
                    os.startfile(os.path.join(temp_dir, 'Clasificados'))
                elif upload_option == "Carpeta local":
                    input_dir = st.text_input("Ruta de la carpeta con archivos PDF", value=r"C:\Users\mario\OneDrive\Documentos\PDFs")
    
    if input_dir and os.path.exists(input_dir):
        pdf_count = len([f for f in os.listdir(input_dir) if f.lower().endswith('.pdf')])
        st.write(f"Se encontraron {pdf_count} archivos PDF en la carpeta")
        
        label_mapping = {
            "ACTANAC": 0,
            "AVPRIVACIDAD": 1,
            "CONBECARIO": 2,
            "CONPLANTA": 3
        }
        
        if st.button("Iniciar clasificación", type="primary"):
            with st.spinner("Procesando documentos..."):
                conteo_resultados, resultados_detallados = procesar_carpeta_principal(input_dir, label_mapping)
                
                # Mostrar resultados
                st.success("Clasificación completada con éxito! 🎉")
                st.subheader("Resumen de clasificación")
                
                df_resultados = pd.DataFrame(list(conteo_resultados.items()), columns=["Categoría", "Cantidad"])
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.bar_chart(df_resultados.set_index("Categoría"))
                
                with col2:
                    total = sum(conteo_resultados.values())
                    st.metric("Total de páginas procesadas", total)
                    for cat, count in conteo_resultados.items():
                        if total > 0:
                            st.metric(cat, f"{count} ({count/total*100:.1f}%)")
                
                st.info(f"Los documentos clasificados se han guardado en: {os.path.join(input_dir, 'Clasificados')}")
                if st.button("Abrir carpeta de resultados"):
                    os.startfile(os.path.join(input_dir, 'Clasificados'))
    elif input_dir:
        st.error("La carpeta especificada no existe")