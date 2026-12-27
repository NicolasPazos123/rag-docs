from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = InMemoryVectorStore.load("vector_store.json", embeddings)


@tool
def buscar_documentacion(consulta: str) -> str:
    """Busca en la documentación oficial de LangChain sobre tools y memoria.

    Args:
        consulta: Lo que se quiere buscar, en lenguaje natural.
    """
    resultados = vector_store.similarity_search(consulta, k=8)

    contexto = ""
    for doc in resultados:
        contexto += f"[{doc.metadata['source']}, página {doc.metadata['page']}]\n"
        contexto += doc.page_content + "\n\n"

    return contexto


if __name__ == "__main__":
    print(buscar_documentacion.name)
    print(buscar_documentacion.args)
    print(buscar_documentacion.invoke({"consulta": "¿Para qué sirve el docstring?"})[:500])