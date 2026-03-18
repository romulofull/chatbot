from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings  

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# EMBEDDINGS
# =========================
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# =========================
# VECTOR DB
# =========================
db = Chroma(
    persist_directory="vector_db",
    embedding_function=embeddings
)

# =========================
# MODELO
# =========================
llm = Ollama(model="phi3:mini")

# =========================
# SCHEMA
# =========================
class Pregunta(BaseModel):
    texto: str

# =========================
# FUNCIONES AUXILIARES
# =========================
def es_saludo(texto: str) -> bool:
    saludos = ["hola", "buenas", "buenos dias", "buenas tardes", "buenas noches", "hey"]
    return texto.lower().strip() in saludos

# =========================
# ENDPOINT
# =========================
@app.post("/chat")
def chat(data: Pregunta):

    texto_usuario = data.texto.strip()

    # ✅ 1. Manejo de saludo (sin usar IA)
    if es_saludo(texto_usuario):
        return {
            "respuesta": "Hola, somos una agencia de automatización empresarial, ¿en qué podemos ayudarte?"
        }

    # ✅ 2. Búsqueda en la base vectorial
    docs = db.similarity_search_with_score(texto_usuario, k=4)

    # Filtrar resultados poco relevantes (ajusta umbral si quieres)
    docs_filtrados = [doc for doc, score in docs if score < 1.0]

    contexto = "\n".join([doc.page_content for doc in docs_filtrados])

    # ✅ 3. Si no hay contexto útil
    if not contexto.strip():
        return {
            "respuesta": "No tengo información sobre eso en la base de datos."
        }

    # ✅ 4. Prompt estricto (clave)
    prompt = f"""
Responde usando el contexto como base principal.
No inventes información que no esté relacionada.
Si la respuesta no está en el contexto, responde exactamente:
"No tengo información sobre eso."

Responde en español.
Máximo 1 frase.

Contexto:
{contexto}

Pregunta:
{texto_usuario}
"""

    # ✅ 5. Llamada al modelo
    respuesta = llm.invoke(prompt)

    return {"respuesta": respuesta}