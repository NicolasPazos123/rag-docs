import uuid

import streamlit as st
from langchain.messages import HumanMessage, ToolMessage

from agent import agent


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


st.set_page_config(page_title="LangChain Docs", page_icon="📚")
st.title("📚 Pregúntale a la documentación de LangChain")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
    st.session_state.thread_id = str(uuid.uuid4())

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
        with st.spinner("Buscando en la documentación..."):
            respuesta = agent.invoke({"messages": [HumanMessage(pregunta)]}, config=config)
        texto = respuesta["messages"][-1].text
        fuentes = obtener_fuentes(respuesta["messages"])
        st.markdown(texto)
        mostrar_fuentes(fuentes)

    st.session_state.mensajes.append({"rol": "assistant", "texto": texto, "fuentes": fuentes})
