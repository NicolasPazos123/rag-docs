import uuid

import streamlit as st
from langchain.messages import HumanMessage

from agent import agent

st.set_page_config(page_title="LangChain Docs", page_icon="📚")
st.title("📚 Pregúntale a la documentación de LangChain")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
    st.session_state.thread_id = str(uuid.uuid4())

for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["rol"]):
        st.markdown(mensaje["texto"])

pregunta = st.chat_input("Escribe tu pregunta")

if pregunta:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.chat_message("assistant"):
        with st.spinner("Buscando en la documentación..."):
            respuesta = agent.invoke({"messages": [HumanMessage(pregunta)]}, config=config)
        texto = respuesta["messages"][-1].text
        st.markdown(texto)

    st.session_state.mensajes.append({"rol": "assistant", "texto": texto})