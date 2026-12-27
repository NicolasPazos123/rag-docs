from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = InMemoryVectorStore.load("vector_store.json", embeddings)

pregunta = "¿Quién ganó el Mundial 2022?"
resultados = vector_store.similarity_search_with_score(pregunta, k=4)

for doc, score in resultados:
    print(round(score, 3), doc.metadata)
    print(doc.page_content[:150])
    print("-" * 40)