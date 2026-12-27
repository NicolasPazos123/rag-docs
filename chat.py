from langchain.messages import HumanMessage

from agent import agent

config = {"configurable": {"thread_id": "chat-1"}}

print("Pregúntame sobre LangChain. Escribe 'salir' para terminar.")

while True:
    pregunta = input("\nTú: ")
    if pregunta.lower() == "salir":
        break

    entrada = {"messages": [HumanMessage(pregunta)]}

    for paso in agent.stream(entrada, config=config, stream_mode="updates"):
        if "model" in paso:
            mensaje = paso["model"]["messages"][-1]
            for llamada in mensaje.tool_calls:
                print("🔎 Buscando:", llamada["args"]["consulta"])
            if not mensaje.tool_calls:
                print("\nAgente:", mensaje.text)