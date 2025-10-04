import fitz  # PyMuPDF

# Lista de archivos PDF a unir
pdf_files = [r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Documentos\Originales\CLASIFICADOS_ORDENADOS\ACTANAC\ACTANAC_110917.pdf", r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Documentos\Originales\CLASIFICADOS_ORDENADOS\AVPRIVACIDAD\AVPRIVACIDAD_110917.pdf", r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Documentos\Originales\CLASIFICADOS_ORDENADOS\CONBECARIO\CONBECARIO_110917.pdf", r"C:\Users\mario\OneDrive\Documentos\Proyecto Document Clasification\Documentos\Originales\CLASIFICADOS_ORDENADOS\CONPLANTA\CONPLANTA_110917.pdf"]

# Crear un documento vacío
pdf_final = fitz.open()

# Agregar cada PDF al documento final
for pdf in pdf_files:
    with fitz.open(pdf) as pdf_actual:
        pdf_final.insert_pdf(pdf_actual)

# Guardar el PDF combinado
pdf_final.save("archivo_unido.pdf")
pdf_final.close()

print("PDFs combinados exitosamente.")
