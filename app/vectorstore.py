import shutil
from functools import lru_cache

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app import config


@lru_cache(maxsize=1)
def get_embeddings():
    model = config.EMBED_MODEL
    if not model.startswith("models/"):
        model = "models/" + model
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=config.GEMINI_API_KEY,
    )


def _mongo_collection():
    from pymongo import MongoClient
    client = MongoClient(config.MONGODB_URI)
    return client[config.DB_NAME][config.COLLECTION_NAME]


@lru_cache(maxsize=1)
def get_vectorstore():
    embeddings = get_embeddings()

    if config.VECTOR_STORE == "mongodb":
        from langchain_mongodb import MongoDBAtlasVectorSearch
        return MongoDBAtlasVectorSearch(
            collection=_mongo_collection(),
            embedding=embeddings,
            index_name=config.ATLAS_INDEX_NAME,
            relevance_score_fn="cosine",
        )

    from langchain_chroma import Chroma
    return Chroma(
        collection_name="company_docs",
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )


def reset_store():
    """Wipe old chunks (used by ingest). Run before the store is opened."""
    if config.VECTOR_STORE == "mongodb":
        _mongo_collection().delete_many({})
    else:
        shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)