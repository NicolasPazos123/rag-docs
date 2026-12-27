import uuid
from pathlib import Path

import streamlit as st
from langchain.messages import HumanMessage, ToolMessage
from pypdf.errors import PyPdfError

from agent import crear_agente
from file_reader import leer_pdf
from indexing import ARCHIVO_INDICE, cargar_vector_store, crear_vector_store

DOCUMENTOS_LANGCHAIN = ["short-term-memory.pdf", "tools.pdf"]


def empezar_chat(vector_store, nombres):
    """Empieza una conversación nueva sobre esos documentos."""
    st.session_state.agente = crear_agente(vector_store)
    st.session_state.documentos = nombres
    st.session_state.mensajes = []
    st.session_state.thread_id = str(uuid.uuid4())


def procesar_archivos(archivos):
    """Lee los PDFs subidos, los indexa y empieza un chat con ellos."""
    docs = []
    for archivo in archivos:
        paginas = leer_pdf(archivo, archivo.name)
        if not paginas:
            raise ValueError(f"No encontré texto en {archivo.name}. ¿Es un PDF escaneado?")
        docs.extend(paginas)
    empezar_chat(crear_vector_store(docs), [archivo.name for archivo in archivos])


def obtener_fuentes(mensajes):
    """Junta los fragmentos que el agente consultó en la última pregunta."""
    fuentes = []
    for mensaje in reversed(mensajes):
        if isinstance(mensaje, HumanMessage):
            break
        if isinstance(mensaje, ToolMessage):
            fuentes.extend(mensaje.artifact or [])
    return fuentes


def mostrar_fuentes(fuentes):
    """Dibuja los fragmentos en una sección que se abre y se cierra."""
    if not fuentes:
        return
    with st.expander(f"📄 Fragmentos consultados ({len(fuentes)})"):
        for fuente in fuentes:
            st.markdown(f"**{fuente['archivo']}, página {fuente['pagina']}**")
            st.code(fuente["texto"], language=None)


st.set_page_config(page_title="Chat con documentos", page_icon="📚")
st.title("📚 Pregúntale a tus documentos")

# La primera vez, empieza con la documentación de LangChain
if "agente" not in st.session_state:
    if not Path(ARCHIVO_INDICE).exists():
        st.error("Falta el índice. Corre primero: uv run python indexing.py")
        st.stop()
    empezar_chat(cargar_vector_store(), DOCUMENTOS_LANGCHAIN)

with st.sidebar:
    st.header("Tus documentos")
    archivos = st.file_uploader("Sube uno o varios PDFs", type="pdf", accept_multiple_files=True)
    st.caption("No subas nada privado: en el plan gratuito, Google puede usar estos datos para mejorar sus productos.")

    if st.button("Procesar", type="primary", disabled=not archivos):
        try:
            with st.spinner("Leyendo e indexando..."):
                procesar_archivos(archivos)
        except ValueError as error:
            st.error(str(error))
        except PyPdfError:
            st.error("No pude leer uno de los PDFs. Puede estar dañado o tener contraseña.")
        except Exception as error:
            print("Error al indexar:", error)
            st.error("No pude indexar los documentos. Puede ser el límite gratuito de Gemini: espera un minuto e intenta otra vez.")

    if st.button("Volver a la documentación de LangChain"):
        empezar_chat(cargar_vector_store(), DOCUMENTOS_LANGCHAIN)

st.caption("Respondo sobre: " + ", ".join(st.session_state.documentos))

for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["rol"]):
        st.markdown(mensaje["texto"])
        mostrar_fuentes(mensaje["fuentes"])

pregunta = st.chat_input("Escribe tu pregunta")

if pregunta:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta, "fuentes": []})
    with st.chat_message("user"):
        st.markdown(pregunta)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.chat_message("assistant"):
        with st.spinner("Buscando en los documentos..."):
            respuesta = st.session_state.agente.invoke({"messages": [HumanMessage(pregunta)]}, config=config)
        texto = respuesta["messages"][-1].text
        fuentes = obtener_fuentes(respuesta["messages"])
        st.markdown(texto)
        mostrar_fuentes(fuentes)

    st.session_state.mensajes.append({"rol": "assistant", "texto": texto, "fuentes": fuentes})
