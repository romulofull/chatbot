from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

# modelo de embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# cargar base vectorial
db = Chroma(
    persist_directory="vector_db",
    embedding_function=embeddings
)

# modelo IA
llm = Ollama(model="phi3")

while True:

    pregunta = input("\nPregunta: ")

    # buscar contexto
    docs = db.max_marginal_relevance_search(
    pregunta,
    k=4,
    fetch_k=10)   

    contexto = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Responde en español correcto.

Máximo 1 frase.
No cortes palabras.
Contexto:
{contexto}

Pregunta:
{pregunta}
"""

    respuesta = llm.invoke(prompt)

    print("\nRespuesta:", respuesta)