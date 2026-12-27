from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader

def leer_pdf(archivo, nombre: str) -> list[Document]:
    '''Lee un PDF y devuelve un Document por cada página.

    archivo puede ser una ruta de tu disco o un archivo subido en la página web.
    '''
    lector = PdfReader(archivo)
    documentos = []

    for numero, pagina in enumerate(lector.pages, start=1):
        texto = pagina.extract_text()
        if texto.strip():
            documentos.append(Document(page_content=texto, metadata={"source": nombre, "page": numero}))

    return documentos

def leer_carpeta(carpeta: str) -> list[Document]:
    '''Lee todos los PDFs de una carpeta'''
    documentos = []

    for ruta in sorted(Path(carpeta).glob("*.pdf")):
        documentos.extend(leer_pdf(ruta, ruta.name))

    return documentos

if __name__ == "__main__":
    docs = leer_carpeta("pdfs")
    print("Paginas leidas:", len(docs))
    print("Primera:", docs[0].metadata)
    print("Ultima:", docs[-1].metadata)
