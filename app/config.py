import os
from dotenv import load_dotenv

load_dotenv(override=True)

MONGODB_URI = os.getenv("MONGODB_URI")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DB_NAME = os.getenv("DB_NAME", "rag_demo")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma").lower()   # "chroma" or "mongodb"
COLLECTION_NAME = "lc_chunks"
ATLAS_INDEX_NAME = "vector_index"
CHROMA_DIR = "chroma_db"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
TOP_K = 8