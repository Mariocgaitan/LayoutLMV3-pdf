# 📄 Sistema de Clasificación de Documentos con LayoutLMv3

Un sistema de clasificación automática de documentos PDF utilizando el modelo LayoutLMv3 de Microsoft, especialmente diseñado para procesar documentos de recursos humanos y administrativos.

## 🎯 Descripción del Proyecto

Este sistema utiliza inteligencia artificial para clasificar automáticamente documentos PDF en diferentes categorías. El modelo LayoutLMv3 combina información visual y textual para lograr una clasificación precisa de documentos, siendo especialmente efectivo con formularios, contratos y documentos administrativos.

## 🚀 Características Principales

- **Clasificación Automática**: Clasifica documentos en 4 categorías principales
- **Interfaz Web Intuitiva**: Interface desarrollada con Streamlit
- **Procesamiento por Lotes**: Procesa múltiples documentos simultáneamente
- **Soporte GPU**: Aceleración opcional con CUDA
- **Múltiples Formatos de Entrada**: ZIP, PDFs individuales o carpeta local
- **Visualización de Resultados**: Gráficos y métricas detalladas

## 📋 Categorías de Documentos

El sistema clasifica documentos en las siguientes categorías:

| Código | Descripción | Ejemplos |
|--------|-------------|----------|
| **ACTANAC** | Actas de nacimiento | Documentos de identidad civil |
| **AVPRIVACIDAD** | Avisos de privacidad | Documentos de protección de datos |
| **CONBECARIO** | Contratos de becarios | Contratos laborales para becarios |
| **CONPLANTA** | Contratos de planta | Contratos laborales permanentes |

## 🛠️ Tecnologías Utilizadas

- **Python 3.8+**
- **LayoutLMv3** (Microsoft)
- **PyTorch** 
- **Transformers** (Hugging Face)
- **Streamlit** (Interfaz web)
- **PDF2Image** (Conversión de PDF)
- **PyTesseract** (OCR)
- **PIL/Pillow** (Procesamiento de imágenes)

## 📦 Instalación

### 1. Clonar el repositorio
```bash
git clone <url-del-repositorio>
cd LayoutLMV3-Document-Classification