from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# leer archivo
with open("datos/texto_servicios.txt", "r", encoding="utf-8") as f:
    texto = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.create_documents([texto])

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = Chroma.from_documents(
    docs,
    embeddings,
    persist_directory="vector_db"
)

db.persist()

print("Base vectorial creada")