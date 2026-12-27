from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = InMemoryVectorStore.load("vector_store.json", embeddings)
model = init_chat_model("google_genai:gemini-3.5-flash-lite", max_retries=5)

INSTRUCCIONES = """Responde en español usando SOLO el contexto.
Responde primero y de forma directa lo que se pregunta. Ignora los fragmentos que no ayuden.
Después de cada dato, cita entre corchetes el archivo y la página de donde salió.
Si la respuesta no está en el contexto, di solo: "No está en los documentos"."""

pregunta = "¿Qué checkpointer debo usar en producción?"

# 1. Retrieval: buscar los chunks
resultados = vector_store.similarity_search(pregunta, k=8)

# 2. Augmented: armar el contexto
contexto = ""
for doc in resultados:
    print(doc.metadata)
    contexto += f"[{doc.metadata['source']}, página {doc.metadata['page']}]\n"
    contexto += doc.page_content + "\n\n"

# 3. Generation: responder
respuesta = model.invoke([
    SystemMessage(INSTRUCCIONES),
    HumanMessage(f"Contexto:\n{contexto}\nPregunta: {pregunta}"),
])

print(respuesta.text)