from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader

def leer_pdf(ruta: Path) -> list[Document]:
    '''Lee un PDF y devuelve un Document por cada página'''
    lector = PdfReader(ruta)
    documentos = []

    for numero, pagina in enumerate(lector.pages, start=1):
        texto = pagina.extract_text()
        if texto.strip():
            documentos.append(Document(page_content=texto, metadata={"source": ruta.name, "page": numero},))

    return documentos

def leer_carpeta(carpeta: str) -> list[Document]:
    '''Lee todos los PDFs de una carpeta'''
    documentos = []

    for ruta in sorted(Path(carpeta).glob("*.pdf")):
        documentos.extend(leer_pdf(ruta))

    return documentos

if __name__ == "__main__":
    docs = leer_carpeta("pdfs")
    print("Paginas leidas:", len(docs))
    print("Primera:", docs[0].metadata)
    print("Ultima:", docs[-1].metadata)


