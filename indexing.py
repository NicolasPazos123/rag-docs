from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from file_reader import leer_carpeta

load_dotenv()

ARCHIVO_INDICE = "vector_store.json"
MAX_CHUNKS = 100  # para no chocar con el límite por minuto del plan gratuito

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


def crear_vector_store(docs: list[Document]) -> InMemoryVectorStore:
    '''Parte los documentos en chunks, pide sus embeddings y los guarda'''
    chunks = splitter.split_documents(docs)

    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"Es muy largo: salen {len(chunks)} fragmentos y el máximo es {MAX_CHUNKS}.")

    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(chunks)
    return vector_store


def cargar_vector_store() -> InMemoryVectorStore:
    '''Carga el índice de LangChain que ya está guardado en el disco'''
    return InMemoryVectorStore.load(ARCHIVO_INDICE, embeddings)


if __name__ == "__main__":
    vector_store = crear_vector_store(leer_carpeta("pdfs"))
    vector_store.dump(ARCHIVO_INDICE)
    print("Chunks indexados:", len(vector_store.store))
