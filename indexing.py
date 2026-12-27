from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from file_reader import leer_carpeta

load_dotenv()

docs = leer_carpeta("pdfs")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = InMemoryVectorStore(embeddings)
ids = vector_store.add_documents(chunks)

vector_store.dump("vector_store.json")
print("Chunks indexados:", len(ids))