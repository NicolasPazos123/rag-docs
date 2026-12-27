from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore


def crear_tool(vector_store: InMemoryVectorStore):
    """Crea una tool que busca solo en el vector store que recibe."""

    @tool(response_format="content_and_artifact")
    def buscar_documentos(consulta: str) -> tuple[str, list[dict]]:
        """Busca información en los documentos cargados.

        Args:
            consulta: Lo que se quiere buscar, en lenguaje natural.
        """
        resultados = vector_store.similarity_search(consulta, k=8)

        contexto = ""
        fuentes = []
        for doc in resultados:
            contexto += f"[{doc.metadata['source']}, página {doc.metadata['page']}]\n"
            contexto += doc.page_content + "\n\n"
            fuentes.append({
                "archivo": doc.metadata["source"],
                "pagina": doc.metadata["page"],
                "texto": doc.page_content,
            })

        return contexto, fuentes

    return buscar_documentos


if __name__ == "__main__":
    from indexing import cargar_vector_store

    buscar_documentos = crear_tool(cargar_vector_store())
    print(buscar_documentos.name)
    print(buscar_documentos.args)
    print(buscar_documentos.invoke({"consulta": "¿Para qué sirve el docstring?"})[:500])
